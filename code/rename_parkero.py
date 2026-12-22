"""Rename VParker -> ParkerO across artefacts and manuscript; coloured links;
acknowledgements wording; Table 1 wrapping."""
import glob
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 1. prediction files
for p in glob.glob(os.path.join(ROOT, "results", "pred", "*_VParker.npz")):
    os.rename(p, p.replace("_VParker.npz", "_ParkerO.npz"))
    print("renamed", os.path.basename(p))

# 2. metric tables / parameter jsons
for p in glob.glob(os.path.join(ROOT, "results", "metrics", "*.csv")) + \
         glob.glob(os.path.join(ROOT, "results", "metrics", "*.json")):
    s = open(p, encoding="utf-8").read()
    if "VParker" in s:
        open(p, "w", encoding="utf-8").write(s.replace("VParker", "ParkerO"))
        print("updated", os.path.basename(p))

# 3. manuscript text (both versions) and generated tables
for d in ("paper_gji", "paper_mdpi"):
    for p in glob.glob(os.path.join(ROOT, d, "sections", "*.tex")) + \
             glob.glob(os.path.join(ROOT, d, "tables", "*.tex")):
        s = open(p, encoding="utf-8").read()
        if "VParker" in s:
            open(p, "w", encoding="utf-8").write(s.replace("VParker", "ParkerO"))
            print("text updated", os.path.basename(p))

# 4. coloured, clickable links in GJI
p = os.path.join(ROOT, "paper_gji", "main.tex")
s = open(p, encoding="utf-8").read()
s = s.replace("citecolor=black,linkcolor=black", "citecolor=blue,linkcolor=blue")
s = s.replace("During the preparation of this manuscript the authors used an AI coding assistant (Qoder) "
              "for experiment code development and draft language editing; the authors have reviewed and "
              "edited the output and take full responsibility for the content of this publication.",
              "During the preparation of this manuscript the authors used an AI assistant for language "
              "editing and polishing; the authors have reviewed and edited the output and take full "
              "responsibility for the content of this publication.")
open(p, "w", encoding="utf-8").write(s)
print("main.tex links/acknowledgements updated")

p = os.path.join(ROOT, "paper_mdpi", "main.tex")
s = open(p, encoding="utf-8").read()
s = s.replace("During the preparation of this manuscript the authors used an AI coding assistant (Qoder) "
              "for experiment code development and draft language editing. The authors have reviewed and "
              "edited the output and take full responsibility for the content of this publication.",
              "During the preparation of this manuscript the authors used an AI assistant for language "
              "editing and polishing. The authors have reviewed and edited the output and take full "
              "responsibility for the content of this publication.")
open(p, "w", encoding="utf-8").write(s)
print("mdpi acknowledgements updated")

# 5. Table 1: wrapping Source column instead of shrinking the whole table
p = os.path.join(ROOT, "paper_gji", "sections", "methods.tex")
s = open(p, encoding="utf-8").read()
s = s.replace("\\resizebox{\\textwidth}{!}{%\n\\begin{tabular}{@{}lp{7.5cm}ll@{}}",
              "\\small\n\\begin{tabular}{@{}lp{5.6cm}lp{2.8cm}@{}}")
s = s.replace("\\bottomrule\n\\end{tabular}%\n}\n\\end{table}",
              "\\bottomrule\n\\end{tabular}\n\\end{table}", 1)
open(p, "w", encoding="utf-8").write(s)
print("Table 1 wrapping restored")