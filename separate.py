# -*- coding: utf-8 -*-
"""Remove background music from a video's audio, keep speech + action sounds (Demucs htdemucs, CPU).
Output: <out_wav> = vocals + drums*kd + other*ko (bass = mostly music -> dropped)."""
import sys, os, subprocess, numpy as np

def separate(in_media, out_wav, keep_drums=0.6, keep_other=0.35, progress=None, cancel=None, no_voice=False):
    import torch, soundfile as sf
    from demucs.pretrained import get_model
    from demucs.apply import apply_model
    tmp = out_wav + '.in.wav'
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', in_media, '-vn', '-ac', '2', '-ar', '44100', tmp], check=True)
    wav, sr = sf.read(tmp, dtype='float32', always_2d=True); os.remove(tmp)
    model = get_model('htdemucs'); model.eval()
    torch.set_num_threads(max(1, os.cpu_count() - 1))
    x = torch.from_numpy(wav.T.copy())
    ref = x.mean(0); m, s = ref.mean(), ref.std() + 1e-8
    x = (x - m) / s
    n = x.shape[1]; chunk = sr * 30; out = []
    for i in range(0, n, chunk):
        if cancel: cancel()
        with torch.no_grad():
            y = apply_model(model, x[None, :, i:i + chunk], device='cpu', split=True, overlap=0.1, progress=False)[0]
        out.append(y)
        if progress: progress(min(1.0, (i + chunk) / n))
    y = torch.cat(out, dim=-1) * s + m
    names = model.sources  # ['drums','bass','other','vocals']
    st = {k: y[i] for i, k in enumerate(names)}
    mix = (st['drums'] + st['bass'] + st['other']) if no_voice else (st['vocals'] + keep_drums * st['drums'] + keep_other * st['other'])
    sf.write(out_wav, mix.numpy().T, sr)
    return out_wav

if __name__ == '__main__':
    separate(sys.argv[1], sys.argv[2], progress=lambda f: print(f'{f*100:.0f}%', flush=True))
