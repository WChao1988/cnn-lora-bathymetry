"""One-off layout fixes for the GJI manuscript (float specs, resizebox, stratified split, URLs)."""
import glob
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GJI = os.path.join(ROOT, "paper_gji")

# 1. gji.cls float environments take no placement argument: drop [H]
for path in glob.glob(os.path.join(GJI, "sections", "*.tex")) + glob.glob(os.path.join(GJI, "tables", "*.tex")):
    s = open(path, encoding="utf-8").read()
    s2 = s.replace("\\begin{figure}[H]", "\\begin{figure}").replace("\\begin{table}[H]", "\\begin{table}")
    if s2 != s:
        open(path, "w", encoding="utf-8").write(s2)
        print("float spec removed:", os.path.basename(path))

# 2. wide tables: scale to text width instead of tiny fonts
WIDE = ["tables/results_overall.tex", "tables/results_coverage.tex", "tables/params.tex",
        "tables/results_lora.tex"]
for rel in WIDE:
    path = os.path.join(GJI, rel)
    s = open(path, encoding="utf-8").read()
    if "\\resizebox" in s:
        continue
    s = s.replace("\\scriptsize\n", "").replace("\\small\n", "")
    s = s.replace("\\begin{tabular}", "\\resizebox{\\textwidth}{!}{%\n\\begin{tabular}")
    s = s.replace("\\end{tabular}", "\\end{tabular}%\n}")
    open(path, "w", encoding="utf-8").write(s)
    print("resizebox:", rel)

# methods Table 1 (data sources)
path = os.path.join(GJI, "sections", "methods.tex")
s = open(path, encoding="utf-8").read()
if "\\resizebox" not in s:
    s = s.replace("\\begin{tabular}{@{}lp{7.5cm}ll@{}}",
                  "\\resizebox{\\textwidth}{!}{%\n\\begin{tabular}{@{}lp{7.5cm}ll@{}}")
    s = s.replace("\\bottomrule\n\\end{tabular}\n\\end{table}",
                  "\\bottomrule\n\\end{tabular}%\n}\n\\end{table}", 1)
    open(path, "w", encoding="utf-8").write(s)
    print("resizebox: methods tab:data")

# single-spaced tables under the referee double-spacing regime
for path in glob.glob(os.path.join(GJI, "sections", "*.tex")) + glob.glob(os.path.join(GJI, "tables", "*.tex")):
    s = open(path, encoding="utf-8").read()
    if "\\baselinestretch" in s:
        continue
    s2 = s.replace("\\begin{table}\n", "\\begin{table}\n\\renewcommand{\\baselinestretch}{1}\\small\n")
    if s2 != s:
        open(path, "w", encoding="utf-8").write(s2)
        print("single spacing:", os.path.basename(path))

# 3. stratified table split into per-region tables
path = os.path.join(GJI, "sections", "results.tex")
s = open(path, encoding="utf-8").read()
s = s.replace("\\input{tables/results_stratified}",
              "\\input{tables/results_strat_emperor}\n\\input{tables/results_strat_philippine}\n"
              "\\input{tables/results_strat_mariana}")
s = s.replace("(Table~\\ref{tab:strat}, Figure~\\ref{fig:geomorph})",
              "(Tables~\\ref{tab:strat_emperor}--\\ref{tab:strat_mariana}, Figure~\\ref{fig:geomorph})")
s = s.replace("Left column: GEBCO 2025 reference; remaining columns: the seven predicted fields.",
              "Rows: GEBCO 2025 reference and the seven predicted fields; columns: the three regions.")
open(path, "w", encoding="utf-8").write(s)
print("results.tex updated")

# 4. URL breaking
path = os.path.join(GJI, "main.tex")
s = open(path, encoding="utf-8").read()
if "xurl" not in s:
    s = s.replace("\\usepackage[colorlinks=true,citecolor=black,linkcolor=black,urlcolor=blue]{hyperref}",
                  "\\usepackage{xurl}\n\\usepackage[colorlinks=true,citecolor=black,linkcolor=black,urlcolor=blue]{hyperref}")
    open(path, "w", encoding="utf-8").write(s)
    print("xurl added")

# 5. bibliography URLs printed via note (gji.bst ignores the url field)
path = os.path.join(GJI, "references.bib")
s = open(path, encoding="utf-8").read()
s = s.replace("  url={https://www.gebco.net/},\n", "  note={Available at \\url{https://www.gebco.net/}}\n")
s = s.replace("  url={https://www.ncei.noaa.gov/products/multibeam-bathymetry},\n",
              "  note={Available at \\url{https://www.ncei.noaa.gov/products/multibeam-bathymetry}}\n")
open(path, "w", encoding="utf-8").write(s)
print("bib urls -> note")