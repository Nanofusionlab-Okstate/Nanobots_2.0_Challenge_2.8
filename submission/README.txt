Team B (Nanobots 2.0), Mic Hackathon 3, Challenge 2.8: atomic structure from STEM images
Pipeline: CNN lattice + template library + forward STEM simulation + MACE element order + vision-language second opinion + polymorph check + MACE height relaxation

split  images  match_rate  rmsd_matched  MAE_a
  val     315      0.9302        0.0433 0.0598
 test     352      0.9517        0.0395 0.0838

Scoring: pymatgen StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3); RMSD averaged over matched images;
MAE of lattice a over all images. Every setting was chosen on the validation split (315 images, split by
material); the test split (352 images) was never used to choose anything.
