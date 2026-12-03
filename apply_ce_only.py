"""Adds the CE_ONLY flag (plain CE, no fusion, no regularizers). Run from the repo root:
    python apply_ce_only.py
Idempotent: skips files that already contain CE_ONLY. Anchors are single lines, so it does not depend on line numbers."""
import re, sys

def edit(path, anchor_regex, make_new, after=True):
    s = open(path, encoding="utf-8").read()
    if "CE_ONLY" in s or "ce_only" in s:
        print(f"[skip] {path} already patched"); return
    lines = s.split("\n")
    idx = [i for i, l in enumerate(lines) if re.search(anchor_regex, l)]
    if len(idx) != 1:
        sys.exit(f"[ERROR] {path}: anchor {anchor_regex!r} matched {len(idx)} times (expected 1)")
    i = idx[0]
    new = make_new(lines[i])
    lines[i + 1:i + 1] = new if after else []
    open(path, "w", encoding="utf-8").write("\n".join(lines))
    print(f"[ok]   {path}")

# 1) train.py: register the config key
edit("train.py", r"PointPRC_ManiPT\.FUSE_CLEAN_Z\s*=",
     lambda l: ["    cfg.TRAINER.PointPRC_ManiPT.CE_ONLY = False        # True: plain CE on prompt-adapted features (no fusion, no regularizers)"])

# 2) yaml
edit("configs/trainers/PointPRC_ManiPT/custom_ulip.yaml", r"^\s*NO_TDC:\s*False",
     lambda l: ["    CE_ONLY: False              # True: plain CE only (no fusion, no ManiPT/rotation/aug losses)"])

# 3) trainer: three insertions (done on one read/write)
p = "trainers/pointprc_manipt.py"
s = open(p, encoding="utf-8").read()
if "ce_only" in s or "CE_ONLY" in s:
    print(f"[skip] {p} already patched")
else:
    def ins(s, regex, block):
        ms = list(re.finditer(regex, s, flags=re.M))
        if len(ms) != 1:
            sys.exit(f"[ERROR] {p}: anchor {regex!r} matched {len(ms)} times (expected 1)")
        e = ms[0].end()
        return s[:e] + block + s[e:]
    s = ins(s, r"^[ \t]*self\.tau = tau[ \t]*$",
            "\n        self.ce_only = bool(cfg.TRAINER.PointPRC_ManiPT.CE_ONLY)")
    s = ins(s, r"^[ \t]*h_3d = h_3d_raw / h_3d_raw\.norm\(dim=-1, keepdim=True\)[ \t]*$",
            "\n        if self.ce_only:\n"
            "            # plain CE baseline: logits from prompt-adapted features only (no fusion, no frozen branch)\n"
            "            ce_logits = self.logit_scale.exp() * (h_3d @ h_txt.t())\n"
            "            if self.prompt_learner.training:\n"
            "                return {\"logits\": ce_logits}\n"
            "            return ce_logits")
    s = ins(s, r"^[ \t]*def _compute_loss\(self, pts, label\):[ \t]*$",
            "\n        if self.cfg.TRAINER.PointPRC_ManiPT.CE_ONLY:\n"
            "            out = self.model(pts, label)\n"
            "            ce = F.cross_entropy(out[\"logits\"], label)\n"
            "            return ce, {\"loss\": ce.item(), \"l_ce\": ce.item()}\n")
    open(p, "w", encoding="utf-8").write(s)
    print(f"[ok]   {p}")
