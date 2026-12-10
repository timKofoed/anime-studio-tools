#!/usr/bin/env python3
"""analyze_song.py <audio> <lyrics.txt|-> <outdir> [--model small] [--fps 24] [--no-demucs] [--lang en]
Outputs: outdir/analysis.json, report.md, plot.png, vocals.wav (cached), lyrics_aligned.srt"""
import argparse, json, os, re, subprocess, sys, time
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('audio'); ap.add_argument('lyrics'); ap.add_argument('outdir')
ap.add_argument('--model', default='small'); ap.add_argument('--fps', type=int, default=24)
ap.add_argument('--lang', default='en'); ap.add_argument('--no-demucs', action='store_true')
ap.add_argument('--style', help='style prompt file of the song generator (loose mood context only)')
ap.add_argument('--alias', action='append', default=[], help='word=spelling sent to the aligner, e.g. gonna=gonna; repeatable (for slang Whisper spells differently)')
ap.add_argument('--heard-as', action='append', default=[], metavar='VARIANT=WORD', help='extra fuzzy match for re-detection: Whisper hearing VARIANT counts as WORD, e.g. lull=lol; repeatable')
ap.add_argument('--verify-model', default='small')
ap.add_argument('--no-redetect', action='store_true')
ap.add_argument('--no-verify', action='store_true')
ap.add_argument('--sections', type=int, default=0, help='force number of sections (0=auto)')
a = ap.parse_args()
os.makedirs(a.outdir, exist_ok=True)
FPS = a.fps; T0 = time.time(); timing = {}
fr = lambda t: int(round(t * FPS))
def tick(k):
    timing[k] = round(time.time() - T0, 1); print(f'[{timing[k]:7.1f}s] {k}', flush=True)

# 1. decode
wav = os.path.join(a.outdir, 'mix.wav')
subprocess.run(['ffmpeg', '-y', '-v', 'error', '-i', a.audio, '-vn', '-ac', '2', '-ar', '44100', wav], check=True)
import soundfile as sf, librosa
y2, sr0 = sf.read(wav, always_2d=True); dur = len(y2) / sr0
tick('decode')

# 2. silences
p = subprocess.run(['ffmpeg', '-i', wav, '-af', 'silencedetect=noise=-35dB:d=0.4', '-f', 'null', '-'], capture_output=True, text=True)
ss = [float(x) for x in re.findall(r'silence_start: ([\d.]+)', p.stderr)]
se = [float(x) for x in re.findall(r'silence_end: ([\d.]+)', p.stderr)]
silences = [{'start': s, 'end': (se[i] if i < len(se) else dur)} for i, s in enumerate(ss)]

# 3. vocal separation
voc = os.path.join(a.outdir, 'vocals.wav')
stem_path = lambda n: os.path.join(a.outdir, f'stem_{n}.wav')
if not a.no_demucs and not (os.path.exists(voc) and os.path.exists(stem_path('other'))):
    import torch
    from demucs.pretrained import get_model
    from demucs.apply import apply_model
    torch.set_num_threads(os.cpu_count())
    m = get_model('htdemucs'); m.eval()
    x = torch.tensor(y2.T, dtype=torch.float32)
    if sr0 != m.samplerate: x = torch.tensor(librosa.resample(y2.T, orig_sr=sr0, target_sr=m.samplerate), dtype=torch.float32)
    ref = x.mean(0); x = (x - ref.mean()) / (ref.std() + 1e-8)
    with torch.no_grad(): out = apply_model(m, x[None], shifts=0, split=True, overlap=0.25, progress=False)[0]
    out = out * (ref.std() + 1e-8) + ref.mean()
    sf.write(voc, out[m.sources.index('vocals')].T.numpy(), m.samplerate)
    for i_, n_ in enumerate(m.sources):
        if n_ != 'vocals': sf.write(stem_path(n_), out[i_].T.numpy(), m.samplerate)
    tick('demucs')
align_src = wav if a.no_demucs else voc

# 4. music analysis (librosa)
y, sr = librosa.load(wav, sr=22050, mono=True); HOP = 512
oenv = librosa.onset.onset_strength(y=y, sr=sr, hop_length=HOP)
tempo, beats = librosa.beat.beat_track(onset_envelope=oenv, sr=sr, hop_length=HOP)
tempo = float(np.atleast_1d(tempo)[0])
bt = librosa.frames_to_time(beats, sr=sr, hop_length=HOP)
tempo_raw = tempo; tempo_hint = None; tempo_factor = 1; tempo_felt = None
if a.lyrics != '-':
    m_ = re.search(r'\[\s*tempo\s*:?\s*(\d+(?:\.\d+)?)\s*(?:-|–|to)?\s*(\d+(?:\.\d+)?)?\s*bpm[^\]]*\]', open(a.lyrics, encoding='utf-8').read(), re.I)
    if m_:
        lo = float(m_.group(1)); hi = float(m_.group(2) or lo); tempo_hint = [lo, hi]; mid = (lo + hi) / 2
        tempo_factor = min([0.5, 1, 2, 1/3, 3, 2/3, 1.5], key=lambda f: 0 if lo <= tempo_raw*f <= hi else abs(np.log(tempo_raw*f/mid)) + 1)
        if tempo_factor == 0.5 and len(beats) > 2:  # keep the stronger beat phase
            ph2 = int(np.argmax([oenv[beats[k::2]].mean() for k in range(2)])); beats = beats[ph2::2]
        elif tempo_factor == 2 and len(beats) > 1:
            beats = np.round(np.sort(np.concatenate([beats, (beats[:-1] + beats[1:]) / 2]))).astype(int)
        tempo = tempo_raw * tempo_factor
        if re.search(r'half[- ]?time', m_.group(0), re.I): tempo_felt = tempo / 2
        bt = librosa.frames_to_time(beats, sr=sr, hop_length=HOP)
# downbeat approx: phase of 4 with max low-frequency onset energy
S = np.abs(librosa.stft(y, hop_length=HOP)); low = librosa.onset.onset_strength(S=librosa.amplitude_to_db(S[:40]), sr=sr)
ph = int(np.argmax([low[beats[k::4]].mean() if len(beats[k::4]) else 0 for k in range(4)]))
bars_grid = bt[ph::4]; bars = bars_grid; bar_beats = 4
if tempo_felt:  # half-time: phrase bar = 8 grid beats (4 felt beats); pick phase consistent with ph
    ph8 = max([ph, ph + 4], key=lambda k: low[beats[k::8]].mean() if len(beats[k::8]) else 0)
    bars = bt[ph8::8]; bar_beats = 8
rms = librosa.feature.rms(y=y, hop_length=HOP)[0]; rdb = librosa.amplitude_to_db(rms, ref=np.max(rms))
rt = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=HOP)
# sections: beat-synced chroma+mfcc, agglomerative clustering, snapped to bars
chroma = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=HOP)
mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13, hop_length=HOP)
F = np.vstack([librosa.util.normalize(chroma, axis=1), librosa.util.normalize(mfcc, axis=1), librosa.util.normalize(rdb[None], axis=1)])
Fs = librosa.util.sync(F, beats, aggregate=np.median)
k = a.sections or int(np.clip(round(dur / 12), 4, 20))
bnd = librosa.segment.agglomerative(Fs, k)
bnd_t = sorted(set([0.0] + [float(bt[min(b, len(bt) - 1)]) for b in bnd if b > 0]))
snap = lambda t, grid: float(grid[np.argmin(np.abs(grid - t))]) if len(grid) else t
bnd_t = sorted(set([0.0] + [snap(t, bars) for t in bnd_t[1:]])) + [dur]
# recurrence-based labels: cluster section mean features
sec_feats = []
for s0, s1 in zip(bnd_t[:-1], bnd_t[1:]):
    msk = (bt >= s0) & (bt < s1); idx = np.where(msk[:Fs.shape[1]])[0]
    sec_feats.append(Fs[:, idx].mean(1) if len(idx) else Fs.mean(1))
sec_feats = np.array(sec_feats); labels = []; protos = []
for f in sec_feats:
    d = [np.linalg.norm(f - p) for p in protos]
    if d and min(d) < 0.6 * np.median(np.linalg.norm(sec_feats[:, None] - sec_feats[None], axis=2)): labels.append(chr(65 + int(np.argmin(d))))
    else: protos.append(f); labels.append(chr(64 + len(protos)))
def mean_db(s0, s1):
    m = (rt >= s0) & (rt < s1); return float(rdb[m].mean()) if m.any() else -80.0
sections = [{'start': s0, 'end': s1, 'start_frame': fr(s0), 'end_frame': fr(s1), 'label': labels[i], 'energy_db': round(mean_db(s0, s1), 1)} for i, (s0, s1) in enumerate(zip(bnd_t[:-1], bnd_t[1:]))]
# onsets / peaks
on = librosa.onset.onset_detect(onset_envelope=oenv, sr=sr, hop_length=HOP)
strong = on[np.argsort(oenv[on])[::-1][:40]]
peaks = sorted([{'t': float(librosa.frames_to_time(o, sr=sr, hop_length=HOP)), 'strength': float(oenv[o])} for o in strong], key=lambda p: p['t'])
# energy jumps: 1s-smoothed rms delta
W1 = w = int(sr / HOP); sm = np.convolve(rdb, np.ones(w) / w, 'same'); jump = sm[w:] - sm[:-w]
jumps = []
for i in np.argsort(-np.abs(jump)):
    t = float(rt[min(i + w // 2, len(rt) - 1)])
    if abs(jump[i]) < 4 or any(abs(t - j['t']) < 3 for j in jumps): continue
    jumps.append({'t': t, 'delta_db': round(float(jump[i]), 1)})
    if len(jumps) >= 15: break
tick('music')

# 5. lyrics
# Rule: everything inside [...] is a direction for the song model, never sung. All [...] spans are
# removed before alignment (also mid-line) and kept only as metadata.
lines = []; hints = []; cur = None; tags = []; inline_notes = []
ALIAS = dict(x.lower().split('=', 1) for x in a.alias if '=' in x)
def say(t):  # text sent to the aligner: apply --alias spellings, drop quotes
    for k, v in ALIAS.items(): t = re.sub(r"\b%s\b" % re.escape(k), v, t, flags=re.I)
    return re.sub(r'["“”]', '', t)
if a.lyrics != '-':
    for raw in open(a.lyrics, encoding='utf-8'):
        s = raw.strip()
        if not s: continue
        found = re.findall(r'\[([^\]]*)\]', s)
        rest = re.sub(r'\[[^\]]*\]', ' ', s); rest = re.sub(r'\s+', ' ', rest).strip()
        for f_ in found:
            nm, _, desc = f_.partition(':'); nm = nm.strip(); desc = desc.strip()
            if re.match(r'tempo\b', nm, re.I) or re.search(r'\bbpm\b', f_, re.I): tags.append({'kind': 'tempo', 'text': f_}); continue
            if rest: inline_notes.append({'line_index': len(lines), 'note': f_}); continue
            cur = nm; tags.append({'kind': 'section', 'name': nm, 'desc': desc, 'line_index': len(lines)})
        # Rule: (...) is never part of the main line. Delivery notes are directions; anything else is an
        # optional background vocal (e.g. '(yeah)') that we try to locate but never flag or let shift the line.
        DIR = r'\b(whisper\w*|spoken|distant|softly|quiet\w*|shout\w*|sung|harmon\w*|reverb\w*|delay|vocals?|female|male|choir|choral|ad-?libs?|echo\w*|reversed|fading|muffled|spoken-word|auto-?tune\w*)\b'
        dirs_ = []; bgs_ = []
        for pm in re.findall(r'\(([^)]*)\)', rest):
            (dirs_ if re.search(DIR, pm, re.I) else bgs_).append(pm.strip())
        rest = re.sub(r'\s+', ' ', re.sub(r'\([^)]*\)', ' ', rest)).strip()
        for d_ in dirs_: inline_notes.append({'line_index': len(lines), 'note': d_, 'kind': 'paren_direction_stripped'})
        if re.sub(r'[^\w]', '', rest): lines.append({'text': rest, 'tag': cur, 'directions': dirs_, 'background': [{'text': b_} for b_ in bgs_ if re.sub(r'[^\w]', '', b_)]})
        elif bgs_ and lines: lines[-1].setdefault('background', []).extend({'text': b_, 'after_line': True} for b_ in bgs_)
import stable_whisper, torch
torch.set_num_threads(os.cpu_count())
model = stable_whisper.load_model(a.model, device='cpu')
if lines:
    text = '\n'.join(say(l['text']) for l in lines)
    res = model.align(align_src, text, language=a.lang, original_split=True)
    mode = 'forced-align'
else:
    res = model.transcribe(align_src, language=a.lang, vad=True, word_timestamps=True)
    lines = [{'text': s.text.strip(), 'tag': None} for s in res.segments]; mode = 'transcribe'
tick('align')
norm = lambda s: re.sub(r'[^\w]', '', s.lower())
aw = [w for w in res.all_words() if norm(w.word)]
# map aligned words onto lyric words by character stream
lw = []
for li, l in enumerate(lines):
    for t in say(l['text']).split():
        if norm(t): lw.append({'line': li, 'word': t, 'n': len(norm(t))})
pos = 0; cpos = []
for w in aw: cpos.append((pos, pos + len(norm(w.word)), w)); pos += len(norm(w.word))
pos = 0; j = 0
for x in lw:
    s0, s1 = pos, pos + x['n']; pos = s1
    hit = [w for (c0, c1, w) in cpos if c0 < s1 and c1 > s0]
    if hit:
        x['start'] = float(hit[0].start); x['end'] = float(hit[-1].end)
        x['prob'] = float(np.mean([getattr(h, 'probability', 0) or 0 for h in hit]))
for l_i, l in enumerate(lines):
    ws = [x for x in lw if x['line'] == l_i and 'start' in x]
    l['words'] = [{'w': x['word'], 'start': round(x['start'], 3), 'end': round(x['end'], 3), 'start_frame': fr(x['start']), 'end_frame': fr(x['end']), 'prob': round(x['prob'], 2)} for x in ws]
    if ws:
        l['start'] = round(ws[0]['start'], 3); l['end'] = round(ws[-1]['end'], 3)
        l['start_frame'] = fr(l['start']); l['end_frame'] = fr(l['end'])
        l['confidence'] = round(float(np.mean([x['prob'] for x in ws])), 2)
        dd = [x['end'] - x['start'] for x in ws]
        nw = len(ws); ldur = l['end'] - l['start']
        l['flags'] = [f for f, c in [('low_conf', l['confidence'] < 0.35), ('squashed_words', sum(d < 0.05 for d in dd) >= max(1, nw // 3)),
                                     ('too_fast', ldur < 0.12 * nw), ('too_long', ldur > max(15, 1.2 * nw))] if c]
        l['suspect'] = bool(l['flags'])
    else: l['flags'] = ['unaligned']; l['suspect'] = True
# verify: compare each aligned line with what Whisper hears freely in that window
import difflib
if mode == 'forced-align' and not a.no_verify:
    vc = os.path.join(a.outdir, f'verify_{a.verify_model}.json')
    if os.path.exists(vc): hw = json.load(open(vc))
    else:
        vm = model if a.verify_model == a.model else stable_whisper.load_model(a.verify_model, device='cpu')
        tr = vm.transcribe(align_src, language=a.lang, vad=True, word_timestamps=True)
        hw = [(x.start, x.end, norm(x.word)) for x in tr.all_words() if norm(x.word)]; json.dump(hw, open(vc, 'w'))
    tick('verify-transcribe')
    for l in lines:
        if l.get('start') is None: continue
        heard = ' '.join(h for s_, e_, h in hw if e_ > l['start'] - 0.3 and s_ < l['end'] + 0.3)
        want = ' '.join(norm(t) for t in say(l['text']).split() if norm(t))
        r_ = difflib.SequenceMatcher(None, want, heard).ratio() if heard else 0.0
        l['heard'] = heard; l['match'] = round(r_, 2)
        if r_ < 0.5: l['flags'].append('not_heard' if r_ < 0.25 else 'sung_differently'); l['suspect'] = True
# targeted re-detection of flagged lines (spoken words, quiet/buried lines)
CANON = {}  # extra fuzzy-match equivalences for odd words; filled from --alias and --heard-as
for k_, v_ in ALIAS.items(): CANON[k_] = v_
for x_ in a.heard_as:
    if '=' in x_:
        k_, v_ = x_.lower().split('=', 1); CANON[k_.strip()] = v_.strip()
def canon(t): return ' '.join(CANON.get(x, x) for x in t.split())
def fuzzy(want, heard):
    return difflib.SequenceMatcher(None, canon(want), canon(heard)).ratio() if heard else 0.0
redetect_log = []
if mode == 'forced-align' and not a.no_redetect and not a.no_demucs:
    import tempfile
    tmpd = os.path.join(a.outdir, 'redetect'); os.makedirs(tmpd, exist_ok=True)
    srcs = {'mix': wav, 'vocals': voc}
    if os.path.exists(stem_path('other')):
        vo = os.path.join(a.outdir, 'stem_vocals+other.wav')
        if not os.path.exists(vo):
            v_, srv_ = sf.read(voc, always_2d=True); o_, _ = sf.read(stem_path('other'), always_2d=True); n_ = min(len(v_), len(o_))
            sf.write(vo, v_[:n_] + o_[:n_], srv_)
        srcs['vocals+other'] = vo
    ENH = 'highpass=f=150,lowpass=f=6000,dynaudnorm=f=150:g=7:p=0.9,acompressor=threshold=-24dB:ratio=4:attack=5:release=80,volume=4dB'
    def good(l): return l.get('start') is not None and not l.get('suspect')
    i = 0
    while i < len(lines):
        if good(lines[i]): i += 1; continue
        j = i
        while j + 1 < len(lines) and not good(lines[j + 1]): j += 1
        grp = lines[i:j + 1]
        w0 = max(0.0, (lines[i - 1]['end'] - 0.5) if i > 0 and good(lines[i - 1]) else 0.0)
        w1 = min(dur, (lines[j + 1]['start'] + 0.5) if j + 1 < len(lines) and good(lines[j + 1]) else dur)
        text_ = '\n'.join(say(l['text']) for l in grp); want = ' '.join(norm(x) for x in say(' '.join(l['text'] for l in grp)).split())
        best = None
        for sname, spath in srcs.items():
            for enh in (False, True):
                clip = os.path.join(tmpd, f'w{i}_{sname}_{"enh" if enh else "raw"}.wav')
                cmd = ['ffmpeg', '-y', '-v', 'error', '-ss', f'{w0:.3f}', '-to', f'{w1:.3f}', '-i', spath, '-ac', '1', '-ar', '16000']
                if enh: cmd += ['-af', ENH]
                subprocess.run(cmd + [clip], check=True)
                try:
                    fr_ = model.transcribe(clip, language=a.lang, vad=False, word_timestamps=True, suppress_silence=False, condition_on_previous_text=False, verbose=None)
                    heard = ' '.join(norm(x.word) for x in fr_.all_words() if norm(x.word))
                    ar_ = model.align(clip, text_, language=a.lang, original_split=True, vad=False, suppress_silence=False)
                except Exception as e_:
                    redetect_log.append({'window': [w0, w1], 'variant': f'{sname}/{enh}', 'error': str(e_)[:200]}); continue
                ws_ = [x for x in ar_.all_words() if norm(x.word)]
                if not ws_: continue
                conf = float(np.mean([x.probability or 0 for x in ws_])); mt = fuzzy(want, heard)
                score = 0.5 * conf + 0.5 * mt
                redetect_log.append({'lines': [l['text'] for l in grp], 'window': [round(w0, 2), round(w1, 2)], 'variant': f"{sname}{'+enh' if enh else ''}", 'conf': round(conf, 2), 'match': round(mt, 2), 'heard': heard})
                if best is None or score > best[0]: best = (score, conf, mt, sname + ('+enh' if enh else ''), ws_, heard)
        old_score = np.mean([0.5 * (l.get('confidence') or 0) + 0.5 * (l.get('match') or 0) for l in grp])
        if best and best[0] > old_score:
            _, conf, mt, vname, ws_, heard = best
            # map words back to lines via char stream
            cp_ = []; pp = 0
            for x in ws_: cp_.append((pp, pp + len(norm(x.word)), x)); pp += len(norm(x.word))
            pp = 0
            for l in grp:
                toks = [norm(t) for t in say(l['text']).split() if norm(t)]; words = []
                for t_, orig in zip(toks, [t for t in l['text'].split() if norm(t)]):
                    s0, s1 = pp, pp + len(t_); pp = s1
                    hit = [x for (c0, c1, x) in cp_ if c0 < s1 and c1 > s0]
                    if hit: words.append({'w': orig, 'start': round(w0 + hit[0].start, 3), 'end': round(w0 + hit[-1].end, 3), 'prob': round(float(np.mean([h.probability or 0 for h in hit])), 2)})
                for x in words: x['start_frame'] = fr(x['start']); x['end_frame'] = fr(x['end'])
                if not words: continue
                lc = float(np.mean([x['prob'] for x in words]))
                l.update(words=words, start=words[0]['start'], end=words[-1]['end'], start_frame=fr(words[0]['start']), end_frame=fr(words[-1]['end']),
                         confidence=round(lc, 2), redetected_by=vname, redetect_window=[round(w0, 2), round(w1, 2)])
                lh = ' '.join(norm(x.word) for x in ws_ if w0 + x.start >= l['start'] - 0.3 and w0 + x.end <= l['end'] + 0.3)
                l['match'] = round(fuzzy(' '.join(toks), heard if len(grp) == 1 else heard), 2)
                l['flags'] = [f for f in ['low_conf' if lc < 0.35 else None, 'weak_match' if mt < 0.5 else None] if f]
                l['suspect'] = bool(l['flags'])
        i = j + 1
    tick('redetect')
# stretched / detached words (reverb tails, delays, held notes, repeats): a low-confidence word that is
# stretched (> 4 s) or far from its neighbour (gap > 2 s) is re-placed using the free transcription's
# timing for the same word if it is heard near the previous word; otherwise it is kept and flagged.
hw_ = hw if 'hw' in dir() else []
for l in lines:
    ws = l.get('words') or []
    for i_ in range(1, len(ws)):
        gap_ = ws[i_]['start'] - ws[i_ - 1]['end']; dw = ws[i_]['end'] - ws[i_]['start']
        if not ((gap_ > 2.0 or dw > 4.0) and ws[i_]['prob'] < 0.3): continue
        t_prev = ws[i_ - 1]['end']; moved = []; ok = True
        for t2 in ws[i_:]:
            cand = [h for h in hw_ if t_prev - 0.3 <= h[0] <= t_prev + 3.0 and difflib.SequenceMatcher(None, canon(norm(t2['w'])), canon(h[2])).ratio() >= 0.75]
            if not cand: ok = False; break
            h = cand[0]; moved.append((t2, h[0], h[1])); t_prev = h[1]
        if ok and moved:
            l['detached_tail'] = {'words': [m_[0]['w'] for m_ in moved], 'was_end': l['end'], 'source': 'free transcription'}
            for t2, s2, e2 in moved:
                t2['start'] = round(float(s2), 3); t2['end'] = round(float(e2), 3); t2['start_frame'] = fr(s2); t2['end_frame'] = fr(e2); t2['moved'] = True
            l['end'] = ws[-1]['end']; l['end_frame'] = fr(l['end']); l['flags'].append('tail_replaced')
        else:
            l['flags'].append('stretched_word')
            conf_w = [x for x in ws[:i_] if x['prob'] >= 0.3] or ws[:i_]
            l['end_confident'] = round(min(l['end'], conf_w[-1]['end'] + 1.0), 3)  # last trusted word + 1 s
        break
    if l.get('start') is not None and l['end'] - l['start'] > max(15, 1.2 * len(ws)) and 'too_long' not in l['flags']:
        l['flags'].append('too_long'); l['suspect'] = True
# locate optional background (...) items inside their line's window (vocals stem, VAD off); never flags
for k_, l in enumerate(lines):
    for bg in l.get('background', []):
        if l.get('start') is None: bg['status'] = 'not detected'; continue
        w0 = max(0, l['start'] - 0.5); nx = [x['start'] for x in lines[k_ + 1:] if x.get('start')]
        w1 = min(dur, (nx[0] if nx else dur) + 0.3, l['end'] + 4)
        clip = os.path.join(a.outdir, f'bg_{k_}.wav')
        subprocess.run(['ffmpeg', '-y', '-v', 'error', '-ss', f'{w0:.3f}', '-to', f'{w1:.3f}', '-i', align_src, '-ac', '1', '-ar', '16000', '-af', 'highpass=f=150,lowpass=f=6000,dynaudnorm=f=150:g=7,volume=4dB', clip], check=True)
        try: tw_ = [x for x in model.transcribe(clip, language=a.lang, vad=False, word_timestamps=True, suppress_silence=False, condition_on_previous_text=False, verbose=None).all_words() if norm(x.word)]
        except Exception: tw_ = []
        want = [norm(x) for x in say(bg['text']).split() if norm(x)]; hit = None
        for i_ in range(len(tw_)):
            seq = ' '.join(norm(x.word) for x in tw_[i_:i_ + len(want)])
            r_ = fuzzy(' '.join(want), seq)
            if r_ >= 0.7 and (hit is None or r_ > hit[0]): hit = (r_, w0 + tw_[i_].start)
        if hit: bg.update(status='heard', t=round(hit[1], 3), frame=fr(hit[1]), match=round(hit[0], 2))
        else: bg['status'] = 'not detected'
# vocal-stem energy bursts: confirm/snap lines that are still weak (short spoken words etc.)
yv_, srv_ = librosa.load(align_src, sr=16000, mono=True)
vab = librosa.amplitude_to_db(librosa.feature.rms(y=yv_, hop_length=160)[0], ref=1.0); vat = np.arange(len(vab)) * 0.01
bursts = []; on_ = vab > -50; s_ = None
for i_ in range(len(on_)):
    if on_[i_] and s_ is None: s_ = vat[i_]
    if (not on_[i_] or i_ == len(on_) - 1) and s_ is not None:
        if bursts and s_ - bursts[-1][1] < 0.25: bursts[-1][1] = vat[i_]
        elif vat[i_] - s_ > 0.08: bursts.append([s_, vat[i_]])
        s_ = None
for k_, l in enumerate(lines):
    if l.get('start') is None or not l.get('suspect'): continue
    lo_ = max([x['end'] for x in lines[:k_] if x.get('end')] or [0]) - 0.05
    hi_ = min([x['start'] for x in lines[k_ + 1:] if x.get('start')] or [dur]) + 0.05
    ov = [[max(b_[0], lo_), min(b_[1], hi_)] for b_ in bursts if b_[1] > l['start'] - 0.5 and b_[0] < l['end'] + 0.5 and b_[1] > lo_ and b_[0] < hi_]
    if ov:
        ns, ne = float(ov[0][0]), float(ov[-1][1])
        # reverb/delay can merge bursts into one long block: only allow bounded moves
        if abs(ns - l['start']) > 1.0: ns = l['start']
        if ne > l['end'] + 1.0 or ne < l['start']: ne = l['end']
        if ns >= ne: ns, ne = l['start'], l['end']
        l['energy_snap'] = {'from': [l['start'], l['end']], 'to': [round(ns, 2), round(ne, 2)]}
        l['start'] = round(ns, 3); l['end'] = round(ne, 3); l['start_frame'] = fr(ns); l['end_frame'] = fr(ne)
        if l.get('words'):
            l['words'][0]['start'] = l['start']; l['words'][0]['start_frame'] = fr(ns)
            l['words'][-1]['end'] = l['end']; l['words'][-1]['end_frame'] = fr(ne)
        l['flags'] = [f for f in l['flags'] if f not in ('low_conf', 'squashed_words', 'too_fast', 'weak_match', 'not_heard')] + (['text_unverified'] if (l.get('match') or 0) < 0.5 else [])
        l['energy_confirmed'] = True; l['suspect'] = bool([f for f in l['flags'] if f != 'text_unverified']) or (l.get('confidence') or 0) < 0.2 and not ov
    elif l.get('suspect'): l['flags'].append('no_vocal_energy')
# delivery: spoken / rapped / sung from pyin on the vocal stem, only where the vocal is loud
for l in lines:
    if l.get('start') is None: continue
    seg = yv_[int(l['start'] * 16000):int(l['end'] * 16000)]
    if len(seg) < 3200: l['delivery'] = 'unclear'; continue
    f0, vf, _ = librosa.pyin(seg, fmin=65, fmax=600, sr=16000, frame_length=1024, hop_length=160)
    loud = vab[int(l['start'] * 100):int(l['start'] * 100) + len(vf)] > -45
    loud = np.pad(loud, (0, len(vf) - len(loud))) if len(loud) < len(vf) else loud
    vfl = vf & loud; voiced = float(vfl.sum() / max(1, loud.sum()))
    st_ = 12 * np.log2(np.where(vfl, f0, np.nan) / 55.0)
    sus = 0; i_ = 0
    while i_ < len(st_):
        if np.isnan(st_[i_]): i_ += 1; continue
        j_ = i_
        while j_ + 1 < len(st_) and not np.isnan(st_[j_ + 1]) and abs(st_[j_ + 1] - st_[i_]) < 0.7: j_ += 1
        if j_ - i_ + 1 >= 15: sus += j_ - i_ + 1
        i_ = j_ + 1
    sus = sus / max(1, vfl.sum()); sd = float(np.nanstd(st_)) if vfl.any() else 0.0
    l['pitch'] = {'voiced': round(voiced, 2), 'sustained': round(sus, 2), 'spread_st': round(sd, 1)}
    l['delivery'] = 'whispered' if voiced < 0.15 else 'spoken' if voiced < 0.3 or sus < 0.3 else ('rapped' if sd < 1.3 else 'sung')
tick('delivery')
# refine line starts to vocal-stem energy onset (whisper starts run ~0.2s late)
yv, srv = librosa.load(align_src, sr=16000, mono=True)
vr = librosa.amplitude_to_db(librosa.feature.rms(y=yv, hop_length=160)[0], ref=np.max); vt = np.arange(len(vr)) * 0.01
for l in lines:
    if l.get('start') is None: continue
    i = np.where((vt > l['start'] - 0.6) & (vt < l['start'] + 0.2))[0]
    cr = [i[k] for k in range(1, len(i)) if vr[i[k-1]] < -35 <= vr[i[k]]]
    l['start_onset'] = round(float(vt[cr[-1]]), 3) if cr else l['start']
    l['start_onset_frame'] = fr(l['start_onset'])
# tag hints -> first line time of each tagged block
sec_tags = [t for t in tags if t['kind'] == 'section']
for k_, t_ in enumerate(sec_tags):
    nxt = sec_tags[k_ + 1]['line_index'] if k_ + 1 < len(sec_tags) else len(lines)
    blk = [l for l in lines[t_['line_index']:nxt] if l.get('start') is not None]
    if blk: hints.append({'tag': t_['name'], 'desc': t_['desc'], 't': blk[0]['start'], 'instrumental': False})
    else:  # tag with no lyrics: lies between previous sung line end and next sung line start
        pv = [l.get('end_confident', l['end']) for l in lines[:t_['line_index']] if l.get('end') is not None]
        nx = [l['start'] for l in lines[t_['line_index']:] if l.get('start') is not None]
        g0 = pv[-1] if pv else 0.0; g1 = nx[0] if nx else dur
        # first strong energy drop inside the gap, else gap start
        m_ = (rt > g0) & (rt < g1); t0 = g0
        if m_.sum() > W1: i_ = np.where(m_)[0]; t0 = float(rt[i_[np.argmin(np.diff(sm[i_]))]]) if len(i_) > 1 else g0
        hints.append({'tag': t_['name'], 'desc': t_['desc'], 't': t0, 'instrumental': True, 'gap': [round(g0, 2), round(g1, 2)]})
for s in sections:
    h = [x['tag'] for x in hints if s['start'] - 2 <= x['t'] < s['end'] - 2]
    s['lyric_tags'] = h
    s['vocal_lines'] = sum(1 for l in lines if l.get('start') is not None and s['start'] <= l['start'] < s['end'])

tag_sections = []
for h in hints:
    prev_end = max([l['end'] for l in lines if l.get('end') is not None and l['end'] <= h['t'] + 0.05] or [0.0])
    b = bars[(bars <= h['t'] + 0.3) & (bars >= prev_end - 0.1)]; bb = bt[(bt <= h['t'] + 0.3) & (bt >= prev_end - 0.1)]
    st = float(b[-1]) if len(b) and h['t'] - b[-1] < 2.5 else (float(bb[-1]) if len(bb) else h['t'])
    if h.get('instrumental'): st = h['t']
    gl = (h['gap'][1] - h['gap'][0]) if h.get('gap') else None
    tag_sections.append({'gap_len_s': round(gl, 2) if gl else None, 'gap_len_bars': round(gl / (240 / tempo), 1) if gl else None, 'gap_len_felt_bars': (round(gl / (480 / tempo), 1) if gl and tempo_felt else None), 'tag': h['tag'], 'desc': h.get('desc', ''), 'instrumental': h.get('instrumental', False), 'gap': h.get('gap'), 'first_vocal': h['t'], 'start_bar': round(st, 3), 'start_frame': fr(st)})
# arrangement check: per tag section, mix and vocal-stem energy vs descriptions
style = open(a.style, encoding='utf-8').read().strip() if a.style else ''
def vdb(s0, s1):
    m = (vt >= s0) & (vt < s1); return float(np.percentile(vr[m], 75)) if m.any() else -80.0
for k_, t_ in enumerate(tag_sections):
    s0 = t_['start_bar']; s1 = tag_sections[k_ + 1]['start_bar'] if k_ + 1 < len(tag_sections) else dur
    t_['end'] = round(s1, 3); t_['mix_db'] = round(mean_db(s0, s1), 1); t_['vocal_db_p75'] = round(vdb(s0, s1), 1)
checks = []  # no style-vs-audio comparison: song generators rarely follow arrangement directions
# 6. cut candidates
cands = []
def add(t, score, why):
    t = snap(t, bt) if len(bt) else t
    for c in cands:
        if abs(c['t'] - t) < 0.25: c['score'] += score; c['why'].append(why); return
    cands.append({'t': t, 'score': score, 'why': [why]})
for s in sections[1:]: add(s['start'], 5, f"section {s['label']} starts")
for h in hints: add(snap(h['t'], bars) if abs(snap(h['t'], bars) - h['t']) < 1.5 else h['t'], 4, f"[{h['tag']}] begins")
for l in lines:
    if l.get('start') is None: continue
    b = snap(l['start'], bars)
    if abs(b - l['start']) < 0.6: add(b, 2, f"downbeat at line '{l['text'][:30]}'")
for j in jumps: add(j['t'], min(4, abs(j['delta_db']) / 3), f"energy {'+' if j['delta_db']>0 else ''}{j['delta_db']} dB")
for s in silences:
    if s['end'] < dur - 0.5: add(s['end'], 2, 'end of silence')
for p_ in sorted(peaks, key=lambda p: -p['strength'])[:15]: add(p_['t'], 1, 'strong onset')
for c in cands: c['t'] = round(c['t'], 3); c['frame'] = fr(c['t']); c['score'] = round(c['score'], 1)
cands.sort(key=lambda c: -c['score'])

out = {'audio': os.path.abspath(a.audio), 'duration': dur, 'fps': FPS, 'bpm': round(tempo, 2), 'bpm_raw': round(tempo_raw, 2), 'bpm_hint': tempo_hint, 'bpm_factor': tempo_factor, 'bpm_felt': (round(tempo_felt, 2) if tempo_felt else None), 'bars_grid': [round(float(t), 3) for t in bars_grid], 'bar_beats_used': bar_beats, 'lyric_tags': tags, 'inline_notes': inline_notes, 'downbeat_phase_guess': ph,
       'beats': [round(float(t), 3) for t in bt], 'bars': [round(float(t), 3) for t in bars], 'sections': sections,
       'silences': silences, 'onset_peaks': peaks, 'energy_jumps': jumps, 'lyrics_mode': mode, 'whisper_model': a.model,
       'lines': lines, 'redetect_log': redetect_log, 'style_prompt': style, 'arrangement_checks': checks, 'tag_sections': tag_sections, 'cut_candidates': cands, 'energy_curve_1s': [round(float(sm[(rt >= t)].tolist()[0]), 1) for t in np.arange(0, dur - 1, 1.0)],
       'timing_s': timing}
json.dump(out, open(os.path.join(a.outdir, 'analysis.json'), 'w'), indent=1)

# srt
def ts(t): h, r = divmod(t, 3600); m, s = divmod(r, 60); return f"{int(h):02}:{int(m):02}:{s:06.3f}".replace('.', ',')
with open(os.path.join(a.outdir, 'lyrics_aligned.srt'), 'w') as f:
    for i, l in enumerate([l for l in lines if l.get('start') is not None], 1): f.write(f"{i}\n{ts(l['start'])} --> {ts(l['end'])}\n{l['text']}\n\n")

# 7. plot
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
fig, ax = plt.subplots(3, 1, figsize=(max(16, dur / 6), 9), sharex=True)
tt = np.linspace(0, dur, len(y)); ax[0].plot(tt[::50], y[::50], lw=0.3, color='gray'); ax[0].set_ylabel('wave')
ax[1].plot(rt, sm, color='tab:red'); ax[1].set_ylabel('RMS dB (1s)')
for b in bars: ax[1].axvline(b, color='k', alpha=0.08)
cols = plt.cm.tab10
for s in sections:
    for x_ in ax: x_.axvspan(s['start'], s['end'], color=cols((ord(s['label']) - 65) % 10), alpha=0.12)
    ax[0].text(s['start'], ax[0].get_ylim()[1] * 0.85, f"{s['label']} {s['start']:.1f}", fontsize=8)
for i, l in enumerate(lines):
    if l.get('start') is None: continue
    ax[2].barh(i % 6, l['end'] - l['start'], left=l['start'], color='orange' if not l.get('suspect') else 'red', alpha=0.7)
    ax[2].text(l['start'], i % 6, l['text'][:28], fontsize=6, va='center')
for c in cands[:20]:
    for x_ in ax: x_.axvline(c['t'], color='blue', ls='--', lw=0.7)
ax[2].set_ylabel('lyric lines'); ax[2].set_xlabel('seconds'); ax[2].set_xticks(np.arange(0, dur, 10))
plt.tight_layout(); plt.savefig(os.path.join(a.outdir, 'plot.png'), dpi=80)

# 8. report
R = [f"# Song analysis: {os.path.basename(a.audio)}", '', f"Duration {dur:.2f}s ({fr(dur)} frames @ {FPS} fps) | BPM ≈ {tempo:.1f} grid (raw {tempo_raw:.1f}, hint {tempo_hint}{f', felt half-time {tempo_felt:.1f}' if tempo_felt else ''}) | beat {60/tempo:.3f}s = {FPS*60/tempo:.2f} frames | grid bar (4 beats) {240/tempo:.2f}s = {FPS*240/tempo:.1f} frames{f' | felt bar (8 grid beats, used for snapping) {480/tempo:.2f}s = {FPS*480/tempo:.1f} frames' if tempo_felt else ''} | lyrics: {mode} ({a.model})", '',
     '## Sections (bar-snapped, labels = similarity clusters)', '', '| # | label | start | end | frames | energy dB | lyric tags | lines |', '|---|---|---|---|---|---|---|---|']
for i, s in enumerate(sections): R.append(f"| {i} | {s['label']} | {s['start']:.2f} | {s['end']:.2f} | {s['start_frame']}–{s['end_frame']} | {s['energy_db']} | {', '.join(s['lyric_tags'])} | {s['vocal_lines']} |")
R += ['', '## Sections from lyric tags (start snapped to preceding bar line)', '', '| tag | first vocal | bar start | frame |', '|---|---|---|---|']
for t_ in tag_sections: R.append(f"| {t_['tag']}{' (instrumental; vocal gap '+str(t_['gap'])+f" = {t_['gap_len_s']}s ≈ {t_['gap_len_bars']} bars of 4 grid beats)" if t_['instrumental'] else ''} | {t_['first_vocal']:.2f} | {t_['start_bar']:.2f} | {t_['start_frame']} |")
R += ['', '## Measured energy per lyric-tag section (descriptions are directions, not verified)', '', '| tag | start | end | mix dB | vocal dB p75 | description |', '|---|---|---|---|---|---|']
for t_ in tag_sections: R.append(f"| {t_['tag']} | {t_['start_bar']:.2f} | {t_['end']:.2f} | {t_['mix_db']} | {t_['vocal_db_p75']} | {t_.get('desc','')} |")
if style: R += ['', '**Style prompt (loose mood/genre context only; not used for structure):** ' + style]
R += ['', '## Lyric lines', '', '| start | onset-refined | end | frames | conf | text |', '|---|---|---|---|---|---|']
for l in lines:
    if l.get('start') is None: R.append(f"| – | – | – | – | – | {l['text']} (unaligned) |"); continue
    R.append(f"| {l['start']:.2f} | {l['start_onset']:.2f} | {l['end']:.2f} | {l['start_frame']}–{l['end_frame']} | {l.get('confidence')}{' ⚠ '+','.join(l['flags']) if l['suspect'] else ''}{' match '+str(l.get('match')) if 'match' in l else ''}{' · '+l.get('delivery','')}{' · via '+l['redetected_by'] if l.get('redetected_by') else ''} | {'['+l['tag']+'] ' if l['tag'] else ''}{l['text']} |")
bgl = [(l['text'], b_) for l in lines for b_ in l.get('background', [])]
if bgl or inline_notes:
    R += ['', '## Parentheses (never part of the main line)', '']
    R += [f"- direction stripped: ({n_['note']}) on line {n_['line_index'] + 1}" for n_ in inline_notes if n_.get('kind') == 'paren_direction_stripped']
    R += [f"- background ({b_['text']}) in '{t_[:40]}': " + (f"heard at {b_['t']:.2f}s (f{b_['frame']})" if b_.get('status') == 'heard' else 'not detected') for t_, b_ in bgl]
bad = [l for l in lines if l.get('suspect')]
R += ['', '## Missing / sung differently / weak alignment', ''] + [f"- {l['text']}: {','.join(l['flags'])}; heard: \"{l.get('heard','')}\"" for l in bad]
R += ['', '## Top cut candidates', '', '| t | frame | score | why |', '|---|---|---|---|']
for c in cands[:30]: R.append(f"| {c['t']:.2f} | {c['frame']} | {c['score']} | {'; '.join(c['why'])} |")
R += ['', '## Silences (< -35 dB, ≥0.4 s)', ''] + [f"- {s['start']:.2f}–{s['end']:.2f}" for s in silences]
R += ['', '## Energy jumps', ''] + [f"- {j['t']:.2f}s ({fr(j['t'])}f): {j['delta_db']:+} dB" for j in sorted(jumps, key=lambda j: j['t'])]
R += ['', f"Runtime: {timing}", '', 'Word-level timings are in analysis.json (lines[].words). ⚠ = low confidence / implausible timing: check by ear.']
open(os.path.join(a.outdir, 'report.md'), 'w').write('\n'.join(R))
tick('done')
