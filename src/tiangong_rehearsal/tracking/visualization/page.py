"""Write an offline player whose media paths resolve beside the page under file://."""
import json


def write_page(out, clips):
    page = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>天工 · 闭环回放</title>
<style>
:root{color-scheme:dark;font:16px/1.5 "Noto Sans CJK SC","Microsoft YaHei",system-ui,sans-serif;color:#e8eef1;background:#121a20}
*{box-sizing:border-box}body{margin:0}main{max-width:1240px;margin:auto;padding:16px 22px 22px}
header,nav{display:flex;align-items:center;gap:12px;flex-wrap:wrap}header{justify-content:space-between;margin-bottom:10px}
h1{font-size:24px;font-weight:620;line-height:1.3;margin:0}header span,small{color:#b2c2ca}nav{margin-bottom:10px}
label{font-size:14px;color:#bfcbd0}select,button{margin-left:4px;background:#223039;color:#edf3f5;border:1px solid #495c66;border-radius:5px;padding:5px 9px;font:inherit}
button{cursor:pointer;margin:0}button:hover,select:hover{border-color:#70b9b3}button:focus-visible,select:focus-visible{outline:2px solid #80d4cb;outline-offset:2px}
video{display:block;width:100%;max-height:78vh;background:#10171c;border:1px solid #34434c}small{display:block;margin-top:7px}
@media(max-width:600px){main{padding:12px}h1{font-size:20px}nav{gap:7px}label{font-size:13px}select,button{padding:4px}}
</style>
<main><header><h1>天工闭环回放</h1><span>43 路连续策略 · 第 30,000 轮</span></header>
<nav aria-label="回放控制">
<label>留出片段 <select id="clip"></select></label>
<label>相对仿真原速 <select id="speed"><option value="1">0.2×</option><option value="2.5">0.5×</option><option value="5">1×</option></select></label>
<button id="back" type="button">上一帧</button><button id="next" type="button">下一帧</button></nav>
<video id="movie" controls loop playsinline preload="auto" aria-label="原始头部画面、参考和两路实际执行的同步视频"></video>
<small>暂停时用左右方向键逐帧查看。每帧对应 20 ms 的仿真运动。</small>
<p id="error" role="alert" hidden></p></main>
<script type="application/json" id="clips">CLIP_DATA</script>
<script>
const clips = JSON.parse(document.querySelector("#clips").textContent);
const menu = document.querySelector("#clip"), speed = document.querySelector("#speed"), video = document.querySelector("#movie");
const message = document.querySelector("#error");
for (const [i,c] of clips.entries()) {
  menu.add(new Option((i+1)+" / "+clips.length+"　"+c.vendor+"　"+c.source.slice(-8),String(i)));
}
function show(play) {
  const c = clips[Number(menu.value)];
  message.hidden = true;
  video.poster = c.poster;
  video.src = c.file;
  video.defaultPlaybackRate = Number(speed.value);
  video.playbackRate = Number(speed.value);
  if (play) video.play().catch(()=>{});
}
function step(delta) {
  if (!Number.isFinite(video.duration)) return;
  video.pause();
  const c = clips[Number(menu.value)], fps = c.video_fps;
  const i = Math.floor(video.currentTime*fps+1e-6);
  video.currentTime = (Math.max(0,Math.min(c.physical_steps-1,i+delta))+.25)/fps;
}
menu.onchange=()=>show(!video.paused);
speed.onchange=()=>{video.playbackRate=Number(speed.value);};
document.querySelector("#back").onclick=()=>step(-1);
document.querySelector("#next").onclick=()=>step(1);
document.addEventListener("keydown",e=>{
  if (e.target.tagName==="SELECT" || !video.paused) return;
  if (e.key==="ArrowRight" || e.key==="ArrowLeft") { e.preventDefault(); step(e.key==="ArrowRight"?1:-1); }
});
video.addEventListener("error",()=>{message.hidden=false;message.textContent="视频读取失败，请将此页面与同目录的 MP4 一起打开。";});
show(false);
</script></html>"""
    data = json.dumps(clips,ensure_ascii=False).replace("<","\\u003c")
    tmp = out/"index.html.tmp"
    tmp.write_text(page.replace("CLIP_DATA",data),encoding="utf-8")
    tmp.replace(out/"index.html")
