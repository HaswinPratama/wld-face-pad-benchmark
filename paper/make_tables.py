"""Generate the LaTeX tables and data figures of the paper from the benchmark results.

Reads results/analysis.json (or published/analysis.json) and the split manifests (manifests/*.csv, or splits/*.csv.gz if the
manifests have not been rebuilt) and writes paper/generated/*.tex. Run: python3 -I paper/make_tables.py
"""
import csv, gzip, json, math, os
from pathlib import Path
from statistics import NormalDist

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent
OUT = Path(os.environ.get('OUT', HERE / 'generated'))
OUT.mkdir(exist_ok=True)
DS = ['oulu', 'msu', 'celeba', 'hifi', 'replay']
NAME = {'oulu': 'OULU-NPU', 'msu': 'MSU-MFSD', 'celeba': 'CelebA-Spoof', 'hifi': 'CASIA-HiFiMask', 'replay': 'Replay-Attack'}
ABBR = {'oulu': 'O', 'msu': 'M', 'celeba': 'C', 'hifi': 'H', 'replay': 'R'}
M4 = ['LBP', 'CTA', 'WLD', 'CNN']
# results/ is written by a fresh run; published/ holds the file behind the numbers in the paper
ANALYSIS = BENCH / 'results' / 'analysis.json'
if not ANALYSIS.exists():
    ANALYSIS = BENCH / 'published' / 'analysis.json'
A = json.load(open(os.environ.get('ANALYSIS', ANALYSIS)))


def f2(x, d=2):
    return f'{x:.{d}f}'


def n(x):
    return f'{x:,}'.replace(',', '{,}')


# Float placement. The professor's rule: every table and figure sits at the very top or the very
# bottom of a page, never in the middle. A column float under a full-width (*) float is not at the
# top, so those go to the bottom ('!b'). Full-width floats can only go to the top in IEEEtran.
PLACE = {'tab_protocols': '!b', 'tab_breakdown': '!b', 'fig_illum': '!b', 'fig_det': '!b', 'tab_cost': '!b'}


def write(name, s):
    s = s.replace('}[!t]', '}[' + PLACE.get(name, '!t') + ']', 1)
    (OUT / f'{name}.tex').write_text(s)
    print('wrote', name)


# ---------------------------------------------------------------- Table I: databases
def tab_datasets():
    rows = []
    attacks = {'oulu': 'Print, replay', 'msu': 'Print, replay', 'celeba': 'Diverse 2D, 3D',
               'hifi': '3D mask', 'replay': 'Print, replay'}
    for ds in DS:
        R = list(csv.DictReader(open(BENCH / 'manifests' / f'{ds}.csv') if (BENCH / 'manifests' / f'{ds}.csv').exists()
                                  else gzip.open(BENCH / 'splits' / f'{ds}.csv.gz', 'rt')))
        subj = [len({r['subject'] for r in R if r['split'] == s}) for s in ('train', 'dev', 'test')]
        imgs = [sum(r['split'] == s for r in R) for s in ('train', 'dev', 'test')]
        rows.append(f'{NAME[ds]} & {"/".join(n(x) for x in subj)} & {n(imgs[0])} & {n(imgs[1])} & {n(imgs[2])} & {attacks[ds]} \\\\')
    write('tab_datasets', r"""\begin{table}[!t]
\caption{Databases and Subject-Disjoint Splits (Images; Bona Fide\,:\,Attack $=$ 1\,:\,3 in Every Split)}
\label{tab:datasets}
\centering
\scriptsize
\setlength{\tabcolsep}{2.6pt}
\begin{tabular}{lcrrrl}
\toprule
\textbf{Database} & \textbf{Subjects (Tr/Dv/Te)} & \textbf{Train} & \textbf{Dev} & \textbf{Test} & \textbf{Attacks} \\
\midrule
""" + '\n'.join(rows) + r"""
\bottomrule
\multicolumn{6}{p{0.95\columnwidth}}{\scriptsize Classifiers are trained on at most 12{,}000 training images (stratified random subset). OULU-NPU: one frame per video; MSU-MFSD and Replay-Attack: 30 frames per video.}
\end{tabular}
\end{table}
""")


# ---------------------------------------------------------------- Table II: intra-dataset
def tab_intra():
    I = A['intra']
    lines = []
    for ds in DS:
        best = min(I[ds][m]['seeds']['hter_mean'] if m == 'CNN' else I[ds][m]['hter'] for m in M4 if m in I[ds])
        bestd = min(I[ds][m]['hter'] for m in ('LBP', 'CTA', 'WLD'))
        cells = []
        for m in M4:
            r = I[ds].get(m)
            if r is None:
                cells += ['--'] * 3; continue
            if m == 'CNN':
                h = r['seeds']['hter_mean']; sd = r['seeds']['hter_std']
                hs = f2(h)
                cells += [hs, f'$\\pm${f2(sd)}', f2(r['seeds']['auc_mean'], 3)]
            else:
                hs = f2(r['hter'])
                if abs(r['hter'] - bestd) < 1e-9:
                    hs = f'\\textbf{{{hs}}}'
                lo, hi = r['hter_ci']
                cells += [hs, f'[{f2(lo, 1)}, {f2(hi, 1)}]', f2(r['auc'], 3)]
        lines.append(f'{NAME[ds]} & ' + ' & '.join(cells) + ' \\\\')
    write('tab_intra', r"""\begin{table*}[!t]
\caption{Intra-Dataset Results: HTER (\%) at the Frozen Development-EER Threshold With Its 95\% Subject-Level Bootstrap Confidence Interval, and AUC. Best Descriptor per Database in \textbf{Bold}. CNN: Mean and Standard Deviation Over Seeds}
\label{tab:intra}
\centering
\scriptsize
\setlength{\tabcolsep}{3.4pt}
\begin{tabular}{l ccc ccc ccc ccc}
\toprule
& \multicolumn{3}{c}{\textbf{LBP}~\cite{ref_chingovska}} & \multicolumn{3}{c}{\textbf{CTA}~\cite{ref_boulkenafet}} & \multicolumn{3}{c}{\textbf{WLD}} & \multicolumn{3}{c}{\textbf{CNN}~\cite{ref_mobilenetv3}} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}\cmidrule(lr){11-13}
\textbf{Database} & HTER~$\downarrow$ & 95\% CI & AUC~$\uparrow$ & HTER~$\downarrow$ & 95\% CI & AUC~$\uparrow$ & HTER~$\downarrow$ & 95\% CI & AUC~$\uparrow$ & HTER~$\downarrow$ & s.d. & AUC~$\uparrow$ \\
\midrule
""" + '\n'.join(lines) + r"""
\bottomrule
\end{tabular}
\end{table*}
""")


# ---------------------------------------------------------------- Table III: OULU-NPU protocols
def tab_protocols():
    P = A['protocols']
    src = {'LBP': 'svm_crop_lbp', 'CTA': 'svm_crop_cta', 'WLD': 'svm_crop_wld'}
    cnn = sorted(k for k in P if k.startswith('cnn_'))
    lines = []
    for p in ('1', '2', '3', '4'):
        block = []
        for m in M4:
            ks = [src[m]] if m != 'CNN' else cnn[:1]
            if not ks or ks[0] not in P:
                continue
            t = P[ks[0]][p]
            fmt = (lambda d: f2(d['mean'])) if p in ('1', '2') else (lambda d: f"{f2(d['mean'])}$\\pm${f2(d['std'])}")
            block.append([m, fmt(t['apcer_max']), fmt(t['frr']), fmt(t['acer']), t['acer']['mean']])
        bestd = min(b[4] for b in block if b[0] != 'CNN')
        for i, b in enumerate(block):
            acer = f'\\textbf{{{b[3]}}}' if b[0] != 'CNN' and abs(b[4] - bestd) < 1e-9 else b[3]
            first = f'\\multirow{{{len(block)}}}{{*}}{{{p}}}' if i == 0 else ''
            lines.append(f'{first} & {b[0]} & {b[1]} & {b[2]} & {acer} \\\\')
        if p != '4':
            lines.append('\\midrule')
    write('tab_protocols', r"""\begin{table}[!t]
\caption{OULU-NPU Official Protocols (\%): APCER of the Worst Attack Type, BPCER, and ACER at the Development-EER Threshold; Protocols 3 and 4: Mean$\,\pm\,$s.d. Over the Six Phones. Best Descriptor in \textbf{Bold}}
\label{tab:protocols}
\centering
\scriptsize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{clccc}
\toprule
\textbf{Prot.} & \textbf{Method} & APCER~$\downarrow$ & BPCER~$\downarrow$ & ACER~$\downarrow$ \\
\midrule
""" + '\n'.join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
""")


# ---------------------------------------------------------------- Fig.: cross-dataset heat maps
def fig_cross():
    C = A['cross']
    cell = 0.52
    def panel(m, key, x0, y0, title, fmt, lo, hi, show_rows):
        s = []
        s.append(f'\\node[font=\\scriptsize\\bfseries] at ({x0 + 2.5 * cell:.3f},{y0 + 0.30:.3f}) {{{title}}};')
        for j, te in enumerate(DS):
            s.append(f'\\node[font=\\tiny] at ({x0 + (j + 0.5) * cell:.3f},{y0 + 0.08:.3f}) {{{ABBR[te]}}};')
        for i, tr in enumerate(DS):
            if show_rows:
                s.append(f'\\node[font=\\tiny, anchor=east] at ({x0 - 0.04:.3f},{y0 - (i + 0.5) * cell:.3f}) {{{ABBR[tr]}}};')
            for j, te in enumerate(DS):
                v = C.get(tr, {}).get(m, {}).get(te, {}).get(key)
                if v is None:
                    continue
                frac = max(0.0, min(1.0, (v - lo) / (hi - lo)))
                pct = int(round(100 * frac)) if key == 'hter' else int(round(100 * (1 - frac)))
                col = f'red!{pct}!white'
                xa, ya = x0 + j * cell, y0 - i * cell
                lw = 'very thick' if tr == te else 'thin'
                s.append(f'\\filldraw[fill={col}, draw=black!{60 if tr == te else 15}, {lw}] ({xa:.3f},{ya:.3f}) rectangle ({xa + cell:.3f},{ya - cell:.3f});')
                txt = fmt(v)
                s.append(f'\\node[font=\\tiny, text={"white" if pct > 65 else "black"}] at ({xa + cell / 2:.3f},{ya - cell / 2:.3f}) {{{txt}}};')
        return s
    body = []
    gapx = 5 * cell + 0.42
    for k, m in enumerate(M4):
        body += panel(m, 'hter', k * gapx, 0, m + ' (HTER \\%)', lambda v: f'{v:.0f}' if v >= 10 else f'{v:.1f}', 0, 60, k == 0)
        body += panel(m, 'auc', k * gapx, -5 * cell - 0.55, m + ' (AUC)', lambda v: f'{v:.2f}'[1:] if round(v, 2) < 1 else '1.0', 0.4, 1.0, k == 0)
    body.append(f'\\node[font=\\scriptsize, rotate=90] at (-0.42,{-2.5 * cell:.3f}) {{Training}};')
    body.append(f'\\node[font=\\scriptsize, rotate=90] at (-0.42,{-5 * cell - 0.55 - 2.5 * cell:.3f}) {{Training}};')
    write('fig_cross', r"""\begin{figure*}[!t]
\centering
\begin{tikzpicture}
""" + '\n'.join(body) + r"""
\end{tikzpicture}
\caption{Cross-dataset matrix. Each model is trained and thresholded on the row database and tested, with its frozen threshold, on the column database (O: OULU-NPU, M: MSU-MFSD, C: CelebA-Spoof, H: CASIA-HiFiMask, R: Replay-Attack). Top: HTER (\%; darker is worse); bottom: AUC (darker is worse; values are $0.xx$). Outlined diagonal cells are the intra-dataset results.}
\label{fig:cross}
\end{figure*}
""")


# ---------------------------------------------------------------- Fig.: illumination sweep
def fig_illum():
    L = A['illum']
    base = next(r for r in L if r['kind'] == 'none')
    style = {'LBP': 'blue!70!black, mark=square*', 'CTA': 'orange!85!black, mark=triangle*',
             'WLD': 'teal!80!black, mark=*', 'CNN': 'violet!80!black, mark=diamond*'}
    panels = []
    spec = [('gain', 'gain', 'Gain $k$', 1.0, 'xmode=log, log basis x=2, xtick={0.5,0.7,1,1.4,2}, xticklabels={0.5,0.7,1,1.4,2}'),
            ('offset', 'offset', 'Offset $b$', 0, 'xtick={-50,-25,0,25,50}'),
            ('gamma', 'gamma', 'Gamma $g$', 1.0, 'xmode=log, log basis x=2, xtick={0.5,0.7,1,1.5,2.2}, xticklabels={0.5,0.7,1,1.5,2.2}'),
            ('cast', None, 'Color cast $s$ (cool $<0<$ warm)', 0, 'xtick={-0.3,-0.15,0,0.15,0.3}, xticklabels={$-$.3,$-$.15,0,.15,.3}')]
    for key, kind, xl, x0, opts in spec:
        plots = []
        for m in M4:
            pts = [(x0, base[m.lower()]['hter'])]
            for r in L:
                if kind and r['kind'] == kind:
                    pts.append((r['value'], r[m.lower()]['hter']))
                if not kind and r['kind'] in ('warm', 'cool'):
                    pts.append((r['value'] if r['kind'] == 'warm' else -r['value'], r[m.lower()]['hter']))
            pts.sort()
            plots.append(f'\\addplot[{style[m]}, mark size=1.3pt, semithick] coordinates {{' + ' '.join(f'({a},{b:.2f})' for a, b in pts) + '};')
        panels.append(f'\\nextgroupplot[xlabel={{{xl}}}, {opts}]\n' + '\n'.join(plots))
    ymax = max(r[m.lower()]['hter'] for r in L for m in M4)
    ymax = 10 * math.ceil(ymax / 10 + 0.05)
    write('fig_illum', r"""\begin{figure}[!t]
\centering
\begin{tikzpicture}
\begin{groupplot}[group style={group size=2 by 2, horizontal sep=0.9cm, vertical sep=1.05cm},
  width=0.56\columnwidth, height=3.3cm, ymin=0, ymax=""" + str(ymax) + r""", ylabel={HTER (\%)},
  tick label style={font=\tiny}, label style={font=\scriptsize}, ylabel shift=-3pt, xlabel shift=-3pt,
  legend style={font=\tiny, draw=none, legend columns=4, at={(1.08,1.12)}, anchor=south}]
""" + '\n'.join(panels[:1]) + r"""
\legend{LBP, CTA, WLD, CNN}
""" + '\n'.join(panels[1:]) + r"""
\end{groupplot}
\end{tikzpicture}
\caption{Controlled illumination changes applied to the full-resolution OULU-NPU test frames before face cropping (Section~\ref{sec:illum}); HTER of the OULU-NPU models at their frozen thresholds. The unperturbed result is the point at $k=1$, $b=0$, $g=1$, $s=0$.}
\label{fig:illum_sweep}
\end{figure}
""")


# ---------------------------------------------------------------- Table: breakdowns (session / light)
def tab_breakdown():
    S = A['oulu_session']; Lh = A['hifi_light']
    lights = sorted({int(k) for m in Lh for k in Lh[m]})
    head = ' & '.join([f'S{s}' for s in (1, 2, 3)] + [('Out.' if l == 0 else f'L{l}') for l in lights])
    lines = []
    for m in M4:
        if m not in S:
            continue
        a = [f2(S[m][str(s)]['hter'], 1) for s in (1, 2, 3)]
        b = [f2(Lh[m][str(l)]['hter'], 1) for l in lights] if m in Lh else ['--'] * len(lights)
        lines.append(f'{m} & ' + ' & '.join(a + b) + ' \\\\')
    write('tab_breakdown', r"""\begin{table}[!t]
\caption{HTER (\%) by Acquisition Condition at the Frozen Intra-Dataset Thresholds: OULU-NPU Sessions (S1--S3, Different Illumination and Background) and CASIA-HiFiMask Lighting Codes (L1--L6 Indoor; Out.: Outdoor Scenes)}
\label{tab:breakdown}
\centering
\scriptsize
\setlength{\tabcolsep}{2.6pt}
\begin{tabular}{l ccc """ + 'c' * len(lights) + r"""}
\toprule
& \multicolumn{3}{c}{\textbf{OULU-NPU}} & \multicolumn{""" + str(len(lights)) + r"""}{c}{\textbf{CASIA-HiFiMask}} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-""" + str(4 + len(lights)) + r"""}
\textbf{Method} & """ + head + r""" \\
\midrule
""" + '\n'.join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
""")


# ---------------------------------------------------------------- Table: ablations (input, classifier, fusion)
def tab_ablation():
    IA = A['input_ablation']; CL = A['classifier']
    lines = []
    for d in ('lbp', 'cta', 'wld'):
        c, w = IA.get(f'{d}_crop'), IA.get(f'{d}_whole')
        mi = [CL[f'{d}_{ds}'] for ds in DS if f'{d}_{ds}' in CL and 'mlp_mean' in CL[f'{d}_{ds}']]
        mlp_i = f2(sum(e['mlp_mean'] for e in mi) / len(mi)) if mi else '--'
        mlp_c = f2(sum(e['mlp_cross'] for e in mi) / len(mi)) if mi else '--'
        lines.append(f'{d.upper()} & {f2(c["intra_mean"])} & {f2(c["cross_mean"])} & {f2(w["intra_mean"])} & {f2(w["cross_mean"])} & {mlp_i} & {mlp_c} \\\\')
    F = A['fusion']; WC = A.get('wld_channels', {})
    flines = []
    singles = ['LBP', 'CTA', 'WLD']
    label = {'WLD-Y': 'WLD, $Y$ only', 'WLD-C': 'WLD, $C_bC_r$ only', 'LBP+WLD-Y': 'LBP$+$WLD-$Y$', 'LBP+WLD-C': 'LBP$+$WLD-$C_bC_r$'}
    order = singles + (['WLD-Y', 'WLD-C'] if WC else []) + ['WLD+LBP'] + (['LBP+WLD-Y', 'LBP+WLD-C'] if WC else []) \
        + ['WLD+CTA', 'LBP+CTA', 'LBP+CTA+WLD']
    for name in order:
        intra = []; cross = []
        for ds in DS:
            if name in singles:
                intra.append(A['intra'][ds][name]['hter']); cross.append(A['cross_mean'][name]['per_train'][ds])
            elif name in ('WLD-Y', 'WLD-C'):
                e = WC[ds]['wldy' if name == 'WLD-Y' else 'wldc']; intra.append(e['intra']); cross.append(e['cross_mean'])
            elif name in ('LBP+WLD-Y', 'LBP+WLD-C'):
                e = WC[ds]['wldy' if name == 'LBP+WLD-Y' else 'wldc']; intra.append(e['fused_with_lbp']); cross.append(e['fused_with_lbp_cross'])
            elif name in F.get(ds, {}):
                intra.append(F[ds][name]['intra']['hter']); cross.append(F[ds][name]['cross_mean'])
        assert len(intra) == len(DS), name
        flines.append(f'{label.get(name, name.replace("+", "$+$"))} & ' + ' & '.join(f2(x) for x in intra) + f' & {f2(sum(intra) / len(intra))} & {f2(sum(cross) / len(cross))} \\\\')
        if name == (order[order.index('WLD+LBP') - 1]):
            flines.append('\\midrule')
    write('tab_ablation', r"""\begin{table}[!t]
\caption{Ablations: Mean HTER (\%) Over the Five Databases. Top: Face Crop vs.\ Whole Frame (SVM) and SVM vs.\ MLP (Face Crop, Mean of Five Seeds). Bottom: WLD Channels and Score Fusion (Z-Score Mean Rule), Intra-Dataset per Database (O, M, C, H, R) and Mean Cross-Dataset}
\label{tab:ablation}
\centering
\scriptsize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lcccccc}
\toprule
& \multicolumn{2}{c}{\textbf{Crop, SVM}} & \multicolumn{2}{c}{\textbf{Whole, SVM}} & \multicolumn{2}{c}{\textbf{Crop, MLP}} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}
& Intra & Cross & Intra & Cross & Intra & Cross \\
\midrule
""" + '\n'.join(lines) + r"""
\bottomrule
\end{tabular}

\vspace{6pt}
\setlength{\tabcolsep}{2.4pt}
\begin{tabular}{lccccccc}
\toprule
& \multicolumn{5}{c}{\textbf{Intra-dataset HTER}} & & \\
\cmidrule(lr){2-6}
\textbf{Model} & O & M & C & H & R & \textbf{Mean} & \textbf{Cross} \\
\midrule
""" + '\n'.join(flines) + r"""
\bottomrule
\end{tabular}
\end{table}
""")


# ---------------------------------------------------------------- Table: operating points and per-attack APCER
def tab_ops():
    I = A['intra']
    lines = []
    for ds in DS:
        cells = []
        for m in M4:
            r = I[ds].get(m)
            cells.append(f2(r['apcer_at_dev_bpcer5'], 1) if r else '--')
        for m in M4:
            r = I[ds].get(m)
            cells.append(f2(r['apcer_at_dev_bpcer1'], 1) if r else '--')
        lines.append(f'{NAME[ds]} & ' + ' & '.join(cells) + ' \\\\')
    pai_lines = []
    for ds, pais in (('oulu', ['print', 'replay']), ('replay', ['print', 'mobile', 'highdef']), ('hifi', ['mask1', 'mask2', 'mask3'])):
        for p in pais:
            lab = {'print': 'Print', 'replay': 'Replay', 'mobile': 'Mobile', 'highdef': 'High-def', 'mask1': 'Mask type 1',
                   'mask2': 'Mask type 2', 'mask3': 'Mask type 3'}[p]
            cells = [f2(I[ds][m]['apcer_per_pai'][p], 1) if m in I[ds] else '--' for m in M4]
            pai_lines.append(f'{NAME[ds] if p == pais[0] else ""} & {lab} & ' + ' & '.join(cells) + ' \\\\')
        pai_lines.append('\\midrule')
    pai_lines = pai_lines[:-1]
    write('tab_ops', r"""\begin{table}[!t]
\caption{Payment Operating Points and Attack Types (Intra-Dataset, \%). Top: Test APCER at the Threshold That Gives 5\% and 1\% BPCER on the Development Split. Bottom: APCER per Attack Type at the Development-EER Threshold}
\label{tab:ops}
\centering
\scriptsize
\setlength{\tabcolsep}{2.4pt}
\begin{tabular}{lcccccccc}
\toprule
& \multicolumn{4}{c}{\textbf{APCER @ BPCER$_{\text{dev}}$=5\%}} & \multicolumn{4}{c}{\textbf{APCER @ BPCER$_{\text{dev}}$=1\%}} \\
\cmidrule(lr){2-5}\cmidrule(lr){6-9}
\textbf{Database} & LBP & CTA & WLD & CNN & LBP & CTA & WLD & CNN \\
\midrule
""" + '\n'.join(lines) + r"""
\bottomrule
\end{tabular}

\vspace{6pt}
\setlength{\tabcolsep}{3pt}
\begin{tabular}{llcccc}
\toprule
\textbf{Database} & \textbf{Attack} & LBP & CTA & WLD & CNN \\
\midrule
""" + '\n'.join(pai_lines) + r"""
\bottomrule
\end{tabular}
\end{table}
""")


# ---------------------------------------------------------------- Table: cost
def tab_cost():
    T = A.get('timing')
    if not T:
        return
    lines = []
    for m in ('lbp', 'cta', 'wld', 'cnn'):
        md = T['model'][m]
        dim = n(md['dim']) if 'dim' in md else '--'
        size = f"{md['mb_float32']:.1f}"
        sv = n(md['n_sv']) if 'n_sv' in md else '--'
        par = n(md['params'])
        lines.append(f"{m.upper()} & {dim} & {sv} & {par} & {size} & {(f"{T['feature_ms'][m]:.2f}" if m != 'cnn' else '--')} & {T['classifier_ms'][m]:.2f} \\\\")
    write('tab_cost', r"""\begin{table}[!t]
\caption{Per-Frame Cost on One Apple M2 CPU Thread (OULU-NPU Models). Face Detection, Shared by All Methods, Adds """ + f"{T['face_detection_ms']:.1f}" + r"""~ms}
\label{tab:cost}
\centering
\scriptsize
\setlength{\tabcolsep}{2.8pt}
\begin{tabular}{lcccccc}
\toprule
\textbf{Method} & \textbf{Dim.} & \textbf{SVs} & \textbf{Parameters} & \textbf{MB} & \textbf{Feature (ms)} & \textbf{Classifier (ms)} \\
\midrule
""" + '\n'.join(lines) + r"""
\bottomrule
\multicolumn{7}{p{0.95\columnwidth}}{\scriptsize SVM parameters: support vectors $\times$ (dimension $+$ 1). CNN: MobileNetV3-Small on a $112\times112$ crop; its feature extraction is part of the network.}
\end{tabular}
\end{table}
""")


# ---------------------------------------------------------------- Fig.: DET curves
def fig_det():
    D = A['det']; nd = NormalDist()
    style = {'LBP': 'blue!70!black', 'CTA': 'orange!85!black, densely dashed', 'WLD': 'teal!80!black, very thick', 'CNN': 'violet!80!black, dashdotted'}
    ticks = [0.001, 0.01, 0.05, 0.2, 0.5]
    tickpos = ','.join(f'{nd.inv_cdf(t):.4f}' for t in ticks); ticklab = ','.join(f'{t * 100:g}' for t in ticks)
    lo, hi = nd.inv_cdf(0.0005), nd.inv_cdf(0.6)
    panels = []
    for ds in ('oulu', 'hifi'):
        plots = []
        for m in M4:
            if m not in D[ds]:
                continue
            pts = []
            for a, b in zip(D[ds][m]['apcer'], D[ds][m]['bpcer']):
                a = min(max(a, 0.0005), 0.6); b = min(max(b, 0.0005), 0.6)
                pts.append((nd.inv_cdf(a), nd.inv_cdf(b)))
            pts = [p for i, p in enumerate(pts) if i == 0 or p != pts[i - 1]]
            plots.append(f'\\addplot[{style[m]}, semithick] coordinates {{' + ' '.join(f'({a:.3f},{b:.3f})' for a, b in pts) + '};')
        yl = ', ylabel={BPCER (\\%)}' if ds == 'oulu' else ''
        panels.append(f'\\nextgroupplot[title={{{NAME[ds]}}}{yl}]\n' + '\n'.join(plots))
    write('fig_det', r"""\begin{figure}[!t]
\centering
\begin{tikzpicture}
\begin{groupplot}[group style={group size=2 by 1, horizontal sep=0.55cm, yticklabels at=edge left},
  width=0.58\columnwidth, height=0.58\columnwidth, xmin=""" + f'{lo:.3f}' + ', xmax=' + f'{hi:.3f}' + ', ymin=' + f'{lo:.3f}' + ', ymax=' + f'{hi:.3f}' + r""",
  xtick={""" + tickpos + '}, xticklabels={' + ticklab + '}, ytick={' + tickpos + '}, yticklabels={' + ticklab + r"""},
  xlabel={APCER (\%)}, tick label style={font=\tiny}, label style={font=\scriptsize},
  title style={font=\scriptsize, yshift=-4pt}, grid=major, grid style={black!12},
  legend style={font=\tiny, draw=none, fill=white, fill opacity=0.8, text opacity=1, at={(0.03,0.03)}, anchor=south west}]
""" + panels[0] + r"""
\legend{LBP, CTA, WLD, CNN}
""" + panels[1] + r"""
\end{groupplot}
\end{tikzpicture}
\caption{DET curves on the intra-dataset test splits (normal-deviate axes~\cite{ref_det}); lower left is better.}
\label{fig:det}
\end{figure}
""")


# ---------------------------------------------------------------- Table: invariance-restoring WLD variants
def tab_variants():
    V = A['variants']
    lab = {'wld': ('WLD ($YC_bC_r$)', 'gain on $Y$'), 'wldrgb': ('WLD-RGB', 'channel gains'),
           'wldyrg': ('WLD-$Yrg$', 'global gain'), 'wldgw': ('WLD-GW', 'channel gains'),
           'lbp': ('LBP', 'increasing $f$'), 'cta': ('CTA', 'global gain')}
    order = ('wld', 'wldrgb', 'wldyrg', 'wldgw', 'lbp', 'cta')
    # the five-database means appear only once every variant has been trained and tested on all five databases
    full = all(V[v]['n_intra'] == 5 and V[v]['n_cross'] == 20 for v in order)
    lines = []
    for v in order:
        if v == 'lbp':
            lines.append('\\midrule')
        e = V[v]
        cells = [lab[v][0], lab[v][1], f2(e['intra']['oulu']), f2(e['protocols']['1']),
                 f2(e['sweep']['multiplicative']), f2(e['sweep']['offset_gamma'])]
        if full:
            cells += [f2(e['intra_mean']), f2(e['cross_mean'])]
        lines.append(' & '.join(cells) + ' \\\\')
    cap = (r"WLD Variants That Restore the Invariance (HTER and ACER, \%). OULU-NPU: Intra-Dataset HTER, Protocol~1 ACER, "
           r"and Mean HTER of the Controlled Sweep Over Moderate Multiplicative Changes (Gain $k<1$, Color Casts) and Over "
           r"Offsets and Gamma Changes" + (r". Mean: Intra- and Cross-Dataset HTER Over the Five Databases" if full else ""))
    if full:
        head = (r"& & \multicolumn{4}{c}{\textbf{OULU-NPU}} & \multicolumn{2}{c}{\textbf{Mean}} \\" "\n"
                r"\cmidrule(lr){3-6}\cmidrule(lr){7-8}" "\n"
                r"\textbf{Descriptor} & \textbf{Invariant to} & Intra & P1 & Mult. & Off./$\gamma$ & Intra & Cross \\")
        spec = 'llcccccc'
    else:
        head = (r"& & \multicolumn{4}{c}{\textbf{OULU-NPU}} \\" "\n" r"\cmidrule(lr){3-6}" "\n"
                r"\textbf{Descriptor} & \textbf{Invariant to} & Intra & P1 & Mult. & Off./$\gamma$ \\")
        spec = 'llcccc'
    write('tab_variants', r"""\begin{table}[!t]
\caption{""" + cap + r"""}
\label{tab:variants}
\centering
\scriptsize
\setlength{\tabcolsep}{2.2pt}
\begin{tabular}{""" + spec + r"""}
\toprule
""" + head + r"""
\midrule
""" + '\n'.join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
""")


# ---------------------------------------------------------------- Table: multi-source leave-one-database-out
def tab_loo():
    L = A['loo']; LM = A['loo_mean']
    ms = [m for m in ('LBP', 'CTA', 'WLD', 'WLD-Yrg', 'CNN') if m in LM]
    lines = []
    for ds in DS:
        best = min(L[ds][m]['hter'] for m in ms if m in L[ds])
        cells = []
        for m in ms:
            r = L[ds].get(m)
            if r is None:
                cells.append('--'); continue
            h = f2(r['hter'], 1)
            if abs(r['hter'] - best) < 1e-9:
                h = f'\\textbf{{{h}}}'
            cells.append(f"{h} ({f2(r['auc'], 2)[1:] if round(r['auc'], 2) < 1 else '1.0'})")
        lines.append(f'{NAME[ds]} & ' + ' & '.join(cells) + ' \\\\')
    best = min(LM[m]['hter'] for m in ms)
    mean = []
    for m in ms:
        h = f2(LM[m]['hter'], 1)
        mean.append((f'\\textbf{{{h}}}' if abs(LM[m]['hter'] - best) < 1e-9 else h) + f" ({f2(LM[m]['auc'], 2)[1:]})")
    head = ' & '.join({'WLD-Yrg': 'WLD-$Yrg$'}.get(m, m) for m in ms)
    write('tab_loo', r"""\begin{table}[!t]
\caption{Multi-Source Leave-One-Database-Out: Trained on the Other Four Databases, Tested on the Held-Out One. HTER (\%) at the Pooled Development-EER Threshold and AUC (in Parentheses). CNN: Mean of Three Seeds}
\label{tab:loo}
\centering
\scriptsize
\setlength{\tabcolsep}{2.4pt}
\begin{tabular}{l""" + 'c' * len(ms) + r"""}
\toprule
\textbf{Held out} & """ + head + r""" \\
\midrule
""" + '\n'.join(lines) + r"""
\midrule
Mean & """ + ' & '.join(mean) + r""" \\
\bottomrule
\end{tabular}
\end{table}
""")


if __name__ == '__main__':
    for fn in (tab_datasets, tab_intra, tab_protocols, fig_cross, fig_illum, tab_breakdown, tab_ablation, tab_ops, tab_cost, fig_det,
               tab_variants, tab_loo):
        try:
            fn()
        except (KeyError, StopIteration, ZeroDivisionError, TypeError) as e:
            print('skipped', fn.__name__, type(e).__name__, e)
