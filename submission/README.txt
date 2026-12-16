Team B, Mic Hackathon 3, challenge 2.8 (STEM image -> 2D crystal structure)
Version: v5  (v4 = CNN + templates + physics check + energy pick; v5 = v4 + fine-tuned VLM answer as extra candidate)
a/b naming rule for rectangular tiles (chosen on validation): keep
Images using the VLM's answer: 136

split  images  match_rate  rmsd_matched  MAE_a
  val     315      0.9302        0.0709 0.0598
 test     352      0.9460        0.0737 0.0838

Scoring: pymatgen StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3); RMSD over matched images.
All settings were chosen on the validation split; test was never used to choose anything.
