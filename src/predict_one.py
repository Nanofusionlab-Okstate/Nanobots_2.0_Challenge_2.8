"""
predict_one.py -- our whole pipeline (v4) for ONE image: image + formula -> crystal structure.

Same steps as the scripts, in one function (used by app.py, the demo UI):
  1. CNN (03's best_model.pt)        -> tile shape and size (a, b, gamma)
  2. template library (src/templates) -> up to 30 candidate structures, sorted by shape then size
  3. physics check (Evelyn's simulator, as in 07) -> best candidate, then a, b, gamma refined;
     rescue: if the score stays below 0.9, try up to 30 candidates
  4. energy pick (MACE or CHGNet, as in 13) -> which element goes where when the image cannot tell
  5. optional (v5, as in 15): ask the fine-tuned VLM (12) for its answer, physics-check it, and use it
     if its image score is at most 0.05 lower AND its energy per atom is lower by more than 0.2 eV

    from src.predict_one import Predictor
    P = Predictor()                     # loads the CNN, the library and the energy model once
    out = P.predict(image_uint8, "MoSe2")
    out["answer"], out["score"], out["confidence"], ...
"""
import glob
import sys
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import src.stem_physics_check as psc
from jarvis.core.atoms import Atoms
from src.structure_utils import parse_answer, formula_from_question, atoms_to_answer
from src.templates import TemplatePool, shape_family, rescale

TOP_K, K_CHECK, RESCUE_K, RESCUE_BELOW, ENERGY_MARGIN = 30, 3, 30, 0.9, 0.1
VLM_DQ, VLM_MARGIN = 0.05, 0.2          # chosen on validation by 15_add_vlm_candidate.py


# ------------------------------------------------------------------ CNN (same as 03)
def make_input(x_uint8):
    x = x_uint8.float() / 255.0
    x = (x - x.mean(dim=(1, 2), keepdim=True)) / (x.std(dim=(1, 2), keepdim=True) + 1e-6)
    f = torch.log1p(torch.fft.fftshift(torch.fft.fft2(x), dim=(1, 2)).abs())
    f = (f - f.mean(dim=(1, 2), keepdim=True)) / (f.std(dim=(1, 2), keepdim=True) + 1e-6)
    return torch.stack([x, f], dim=1)


class LatticeNet(nn.Module):
    def __init__(self, model_name, n_classes):
        super().__init__()
        import timm
        self.body = timm.create_model(model_name, pretrained=False, in_chans=2, num_classes=0)
        n = self.body.num_features
        self.drop = nn.Dropout(0.2)
        self.shape_head = nn.Linear(n, n_classes + 1)
        self.reg_head = nn.Linear(n, 3)

    def forward(self, x):
        h = self.drop(self.body(x))
        return self.shape_head(h), self.reg_head(h)


def to_text(s):
    a, b, c, al, be, g = s["cell"]
    lines = [f"{a:.4f} {b:.4f} {c:.4f}", f"{al:.3f} {be:.3f} {g:.3f}"]
    lines += [f"{e} {x:.4f} {y:.4f} {z:.4f}" for e, (x, y, z) in zip(s["el"], s["frac"])]
    return "\n".join(lines) + ". The miller index is (0 0 1)."


def swap_options(a):
    els = list(a.elements)
    counts = pd.Series(els).value_counts()
    groups = [list(g.index) for _, g in counts.groupby(counts) if len(g) > 1]
    opts, seen = [a], {tuple(els)}
    for g in groups:
        for perm in permutations(g):
            m = dict(zip(g, perm))
            for o in list(opts):
                new = tuple(m.get(e, e) for e in o.elements)
                if new not in seen and len(opts) < 8:
                    seen.add(new)
                    opts.append(Atoms(lattice_mat=o.lattice_mat, coords=o.frac_coords,
                                      elements=list(new), cartesian=False))
    return opts


class Predictor:
    def __init__(self, device=None, energy=True):
        self.dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        ck = torch.load(ROOT / "outputs" / "03_train_lattice_cnn" / "best_model.pt",
                        map_location="cpu", weights_only=False)
        self.classes, self.mu, self.sd = ck["classes"], ck["mu"], ck["sd"]
        self.cnn = LatticeNet(ck["args"]["model"], len(self.classes)).to(self.dev)
        self.cnn.load_state_dict(ck["model"])
        self.cnn.eval()

        train = pd.read_parquet(glob.glob(f"{ROOT}/data/c2db_stem/data/train-*.parquet")[0],
                                columns=["id", "question", "answer"])
        self.pool = TemplatePool(train.id, train.question.map(formula_from_question).tolist(),
                                 [parse_answer(t) for t in train.answer])
        self.energies = self._energy_model() if energy else None

    def load_vlm(self, model_dir=None):
        """Loads Qwen2.5-VL-7B + our LoRA adapter (from 12) on the GPU, once."""
        if getattr(self, "vlm", None) is not None:
            return
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        from peft import PeftModel
        model_dir = model_dir or str(ROOT / "models" / "qwen2.5-vl-7b")
        self.vlm_proc = AutoProcessor.from_pretrained(model_dir, min_pixels=256 * 256, max_pixels=256 * 256)
        base = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_dir, torch_dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda")
        self.vlm = PeftModel.from_pretrained(base, ROOT / "outputs" / "12_finetune_vlm" / "lora_adapter").eval()

    @torch.no_grad()
    def vlm_answer(self, img_u8, formula):
        from PIL import Image as _Image
        q = (f"The chemical formula is {formula}. Generate atomic structure description with lattice "
             "lengths, angles, coordinates, and atom types. Also predict the Miller index.")
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q}]}]
        text = self.vlm_proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        enc = self.vlm_proc(text=[text], images=[_Image.fromarray(img_u8).convert("RGB")],
                            return_tensors="pt").to("cuda")
        gen = self.vlm.generate(**enc, max_new_tokens=512, do_sample=False)
        return self.vlm_proc.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()

    def _energy_model(self):
        try:
            from chgnet.model import CHGNet
            m = CHGNet.load(use_device="cpu", verbose=False)
            return lambda ss: [float(x["e"]) for x in m.predict_structure(ss, batch_size=8)]
        except ImportError:
            try:
                from mace.calculators import mace_mp
                from pymatgen.io.ase import AseAtomsAdaptor
                calc = mace_mp(model="small", device="cpu", default_dtype="float64")

                def f(ss):
                    out = []
                    for s in ss:
                        a = AseAtomsAdaptor.get_atoms(s)
                        a.calc = calc
                        out.append(a.get_potential_energy() / len(a))
                    return out
                return f
            except ImportError:
                return None

    # -------------------------------------------------------------- step 1: CNN
    @torch.no_grad()
    def tile(self, img):
        x = torch.tensor(img[None], dtype=torch.uint8).to(self.dev)
        s, r = self.cnn(make_input(x))
        probs = F.softmax(s.float(), 1)[0].cpu().numpy()
        reg = r.float()[0].cpu().numpy() * self.sd + self.mu
        cls = int(probs.argmax())
        gamma = self.classes[cls] if cls < len(self.classes) else float(reg[2])
        return float(reg[0]), float(reg[1]), float(gamma), float(probs.max())

    # -------------------------------------------------------------- full pipeline
    def predict(self, img, formula, progress=print, use_vlm=False):
        img = np.asarray(img)
        if img.ndim == 3:
            img = img[..., :3].mean(-1)
        img_u8 = np.clip(img, 0, 255).astype(np.uint8)
        img_f = img_u8.astype(float)

        progress("1/4 CNN: reading the tile from the image")
        pa, pb, pg, shape_conf = self.tile(img_u8)
        fam = shape_family(pg)

        progress("2/4 template library: finding candidate structures")
        cands = self.pool.candidates(formula, family=fam)
        if not cands:
            raise ValueError(f"no known structure with the formula pattern of {formula}")

        def side(t):
            ta, tb = t.lattice.abc[:2]
            return min(abs(ta - pa) + abs(tb - pb), abs(ta - pb) + abs(tb - pa))
        cands.sort(key=lambda c: (shape_family(c[1].lattice.angles[2]) != fam, side(c[1])))
        cands = cands[:TOP_K]
        texts = [atoms_to_answer(rescale(t, t.lattice.abc[0])) for _, t, _ in cands]   # template size (w=0)

        progress("3/4 physics check: simulating candidates and refining the tile")

        def score(text):
            s = psc.parse_answer(text)
            try:
                _, q, pose = psc.refine(img_f, s, fit_cell=False)
            except Exception:
                q, pose = -1.0, None
            return q, s, pose

        def refine(q, s, pose):
            if pose is None:
                return q, s
            try:
                fixed, q2, _ = psc.refine(img_f, s, pose=(q, *pose))
                if q2 > q:
                    return q2, fixed
            except Exception:
                pass
            return q, s

        scored = [(*score(t), i) for i, t in enumerate(texts[:K_CHECK])]
        q, s, pose, i_best = max(scored, key=lambda x: x[0])
        q, s = refine(q, s, pose)
        rescued = False
        if q < RESCUE_BELOW and len(texts) > K_CHECK:
            more = [(*score(t), i) for i, t in enumerate(texts[K_CHECK:RESCUE_K], start=K_CHECK)]
            q3, s3, p3, i3 = max(scored + more, key=lambda x: x[0])
            if i3 != i_best:
                q3, s3 = refine(q3, s3, p3)
                if q3 > q:
                    q, s, i_best, rescued = q3, s3, i3, True
        structure = parse_answer(to_text(s))

        progress("4/4 energy: choosing which element goes where")
        energy_switched = False
        if self.energies is not None:
            opts = swap_options(structure)
            if len(opts) > 1:
                es = self.energies([o.pymatgen_converter() for o in opts])
                k = int(np.argmin(es))
                if es[0] - es[k] > ENERGY_MARGIN:
                    structure, energy_switched = opts[k], True

        vlm_used = False
        if use_vlm and self.energies is not None:
            progress("5/5 VLM: asking the fine-tuned VLM and checking its answer")
            from pymatgen.core import Composition
            self.load_vlm()
            try:
                vt = self.vlm_answer(img_u8, formula)
                v = parse_answer(vt)
                same = (Composition(" ".join(v.elements)).reduced_formula
                        == Composition(" ".join(structure.elements)).reduced_formula)
            except Exception:
                same = False
            if same:
                qv, sv, pv = score(vt)
                qv, sv = refine(qv, sv, pv)
                vs = swap_options(parse_answer(to_text(sv)))
                ev = self.energies([o.pymatgen_converter() for o in vs])
                k = int(np.argmin(ev))
                e0 = self.energies([structure.pymatgen_converter()])[0]
                if qv >= q - VLM_DQ and ev[k] < e0 - VLM_MARGIN:
                    structure, q, vlm_used = vs[k], qv, True

        conf = "high" if q >= 0.95 else ("medium" if q >= 0.9 else "low")
        _, tmpl, how = cands[i_best]
        return dict(answer=atoms_to_answer(structure), structure=structure, score=float(q),
                    confidence=conf, cnn_tile=(pa, pb, pg), cnn_shape_confidence=shape_conf,
                    template=self.pool.ids[cands[i_best][0]], template_how=how,
                    rescued=rescued, energy_switched=energy_switched, vlm_used=vlm_used)