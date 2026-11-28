"""Build a phone-sized single-file copy of the game.

The full game embeds every model and sound as base64, which makes it ~60 MB: too big for many
phones to open ("Load failed"). This script makes a much smaller copy that still runs from one file:

  * every song and voice clip is re-encoded as mono MP3 (songs 64 kbps, voices 40 kbps),
    keeping the original whenever it is already smaller;
  * duplicate asset tags are dropped;
  * every model (.glb) is gzipped (they shrink ~5x) and unpacked in the browser with
    DecompressionStream before the game's 3D module starts.

usage: python3 tools/build_mobile.py full.html index.html [lite.html]
  lite.html (optional): the same shrunk audio but uncompressed models, for tools/build_site.py
needs ffmpeg on PATH.
"""
import base64, gzip, os, re, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

TAG = re.compile(r'<script type="application/octet-stream" id="([^"]+)">(.*?)</script>', re.S)

UNPACK = r'''<script>
/* Phone build: the models are stored gzipped. Unpack them, put them back where the game expects
   them (base64 text in their <script> tags), then start the game's 3D module. */
(() => {
  const el = document.getElementById('loading');
  const tags = [...document.querySelectorAll('script[data-gz]')];
  const fail = m => { if (el) el.textContent = m; };
  if (!('DecompressionStream' in window)) return fail('This browser is too old to unpack the game. Update iOS / your browser and try again.');
  const b64 = buf => new Promise(res => { const r = new FileReader(); r.onload = () => res(String(r.result).split(',')[1] || ''); r.readAsDataURL(new Blob([buf])); });
  let done = 0;
  (async () => {
    for (const t of tags) {   // one at a time: gentler on a phone's memory
      const bin = Uint8Array.from(atob(t.textContent.trim()), c => c.charCodeAt(0));
      const out = await new Response(new Blob([bin]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
      t.textContent = await b64(out); t.removeAttribute('data-gz');
      done++; if (el) el.textContent = `Reconstituting subject… ${Math.round(done / tags.length * 100)}%`;
    }
    const src = document.getElementById('gameModule').textContent;
    const m = document.createElement('script'); m.type = 'module'; m.textContent = src; document.body.appendChild(m);
  })().catch(e => fail('Could not unpack the game: ' + e.message));
})();
</script>
'''


def shrink_audio(id_, raw, tmp):
    song = id_.startswith('song') or id_ == 'score'
    src, dst = os.path.join(tmp, id_ + '.in.mp3'), os.path.join(tmp, id_ + '.mp3')
    open(src, 'wb').write(raw)
    args = ['-ac', '1', '-ar', '44100', '-b:a', '64k'] if song else ['-ac', '1', '-ar', '24000', '-b:a', '40k']
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', src, *args, dst], check=True)
    new = open(dst, 'rb').read()
    return new if len(new) < len(raw) else raw


def main(src, out, lite=None):
    s = open(src, encoding='utf-8').read()
    found = list(TAG.finditer(s))
    seen, assets = set(), {}
    for m in found:
        if m.group(1) not in seen:
            seen.add(m.group(1)); assets[m.group(1)] = base64.b64decode(m.group(2).strip())
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(8) as ex:
        audio = {i: ex.submit(shrink_audio, i, r, tmp) for i, r in assets.items() if not i.startswith('glb')}
        for i, f in audio.items():
            assets[i] = f.result()

    def rebuild(pack):
        used = set()

        def sub(m):
            i = m.group(1)
            if i in used: return ''   # a duplicate tag
            used.add(i)
            raw = assets[i]
            if pack and i.startswith('glb'):
                return f'<script type="application/octet-stream" id="{i}" data-gz="1">{base64.b64encode(gzip.compress(raw, 9)).decode()}</script>'
            return f'<script type="application/octet-stream" id="{i}">{base64.b64encode(raw).decode()}</script>'
        return TAG.sub(sub, s)

    if lite:
        open(lite, 'w', encoding='utf-8').write(rebuild(False))
    t = rebuild(True)
    i = t.index('<script type="module">'); j = t.index('</script>', i)
    t = t[:i] + '<script type="text/plain" id="gameModule">' + t[i + len('<script type="module">'):j] + '</script>\n' + UNPACK + t[j + len('</script>'):]
    open(out, 'w', encoding='utf-8').write(t)
    print(f'{src}: {os.path.getsize(src) / 1e6:.1f} MB -> {out}: {os.path.getsize(out) / 1e6:.1f} MB')


if __name__ == '__main__':
    main(*sys.argv[1:4])
