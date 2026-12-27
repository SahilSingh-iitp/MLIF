IM = "hippocampus thickness dmn fdg amyloid_pet tau_pet".split()
GEN = "e4 e2 prs rare".split()
CL = "ptau217 ab42_40 nfl gfap mmse moca adas hba1c sbp dbp bmi age".split()
BE = "gait_speed step_cv cadence_cv asymmetry waso efficiency rem_frag pause_ratio articulation lexical latency symbol trail".split()
FEATURES = IM + GEN + CL + BE
GROUPS = ["Imaging","Genomics","Clinical","Behavior"]
LABELS = ["Stable","MCI","Converter"]
