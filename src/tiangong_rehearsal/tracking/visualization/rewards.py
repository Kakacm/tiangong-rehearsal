"""Plot the training and fixed-clip reward histories of a physical tracking run."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator, PercentFormatter, StrMethodFormatter


from ..config.load import load_run_config


def log_rows(path):
    with path.open() as stream:
        rows = [json.loads(line) for line in stream if line.endswith("\n")]
    if rows and [row["iteration"] for row in rows] != list(range(rows[0]["iteration"], rows[0]["iteration"]+len(rows))):
        raise ValueError(f"Discontinuous training log in {path}")
    return rows


def moving_mean(values, window):
    result = np.full(len(values), np.nan)
    if len(values) >= window:
        result[window-1:] = np.convolve(values, np.ones(window)/window, mode="valid")
    return result


def plot_positions(path, out):
    result = json.loads(path.read_bytes())
    records = sorted((int(k), v) for k,v in result["checkpoints"].items())
    groups = (("body_position", "原有 14 个连杆", "#23607c", "o", 1.),
              ("stance_body_position", "新增躯干与踝", "#137d67", "s", .5),
              ("arm_body_position", "新增肘与腕", "#ad5b31", "^", .5))
    w = result["weights"]["body_position_weight"]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8), sharey=True)
    fig.subplots_adjust(left=.09, right=.98, top=.78, bottom=.30, wspace=.13)
    fig.text(.09, .92, "固定回放中的身体位置奖励", size=16, weight="bold", color="#182c37")
    for ax, branch, title in zip(axes, ("robot","human"), ("天工编码器","人侧编码器")):
        for key, label, color, marker, gain in groups:
            weight = gain if key=="body_position" else w*gain
            scores = [v[branch]["terms"][key]/(weight*v[branch]["mean_duration_s"]) for _,v in records]
            ax.plot(range(len(records)), scores, color=color, marker=marker, lw=1.5, label=label)
        ax.set_xticks(range(len(records)), [f"{i:,}" for i,_ in records])
        ax.set_xlabel("采样检查点（轮）")
        ax.set_title(title, loc="left", size=11)
        ax.set_ylim(0, 1.03)
        ax.grid(axis="y", color="#dbe3e6", lw=.7)
    axes[0].set_ylabel("存活步平均位置得分")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.51,.092), ncols=3)
    fig.text(.09, .035, "每项除以自身权重，满分为 1。新增项来自原策略同一物理轨迹的重新评分。", size=9, color="#49616c")
    fig.savefig(out/"body_position_scores.png", dpi=160)
    plt.close(fig)


def plot_logged_terms(rows, out):
    sampled = [r for r in rows if "reward_terms" in r]
    if not sampled:
        return
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    for key, label, color in (("body_position","原有 14 个连杆","#37589b"),
                              ("stance_body_position","新增躯干与踝","#087b71"),
                              ("arm_body_position","新增肘与腕","#b26c28"),
                              ("fall_event","跌倒扣分","#9c3b46")):
        if key in sampled[0]["reward_terms"]:
            ax.plot([r["iteration"] for r in sampled], [r["reward_terms"][key] for r in sampled],
                    label=label, color=color, lw=1.7, marker="o", markersize=3.5)
    ax.axhline(0,color="#8a9ba2",lw=.8)
    ax.grid(axis="y",color="#dbe3e6",lw=.7)
    ax.set_title("新奖励训练中的位置与终止分项",loc="left",fontsize=14,weight="bold",pad=12)
    ax.set_ylabel("每个物理控制步的平均贡献")
    ax.set_xlabel("累计训练轮次")
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.xaxis.set_major_locator(MaxNLocator(6,integer=True))
    handles,labels=ax.get_legend_handles_labels()
    fig.legend(handles,labels,ncols=4,loc="lower center",bbox_to_anchor=(.53,0),fontsize=9)
    fig.subplots_adjust(left=.105,right=.98,top=.85,bottom=.27)
    fig.savefig(out/"body_reward_terms.png",dpi=160)
    plt.close(fig)


def plot_switch(previous, current, out, window):
    setup = json.loads((current/"setup.json").read_bytes())
    cfg = load_run_config(setup)
    boundary = setup["warm_start"]["iteration"]
    fig, axes = plt.subplots(1,2,figsize=(11,4.1),gridspec_kw={"width_ratios":[1.65,1]})
    fig.subplots_adjust(left=.075,right=.98,top=.78,bottom=.22,wspace=.26)
    fig.text(.075,.91,"切换奖励前后的物理训练曲线",fontsize=18,weight="bold",color="#182c37")
    for ax, directory, width, title, color in [(axes[0],previous,100,"原奖励","#087b71"),
                                                (axes[1],current,window,"新增身体位置与跌倒扣分","#914329")]:
        rows=log_rows(directory/"training.jsonl")
        if directory==previous:
            rows=[r for r in rows if r["iteration"]<=boundary]
        it=np.array([r["iteration"] for r in rows])
        values=np.array([r["reward"] for r in rows])
        ax.plot(it,values,color=color,alpha=.24,lw=.7)
        ax.plot(it,moving_mean(values,width),color=color,lw=2)
        ax.set_title(f"{title}  ·  {width} 轮均值",loc="left",fontsize=12)
        ax.set_xlabel("累计训练轮次")
        ax.grid(axis="y",color="#dbe3e6",lw=.7)
        ax.xaxis.set_major_locator(MaxNLocator(5,integer=True))
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        if directory==current:
            ax.axvspan(boundary,min(it[-1],boundary+cfg.algo.warmup),color="#778392",alpha=.10,zorder=0)
        ax.set_xlim(it[0]-1,it[-1])
    axes[0].set_ylabel("每个物理控制步的平均奖励")
    low=min(ax.get_ylim()[0] for ax in axes)
    high=max(ax.get_ylim()[1] for ax in axes)
    for ax in axes:
        ax.set_ylim(low,high)
    fig.text(.075,.04,f"{setup['workers']} 卡环境均值。两侧各用本阶段的奖励公式。右侧灰区为接续后的前 {cfg.algo.warmup} 轮，期间采集物理数据并更新动力学。",
             size=9,color="#49616c")
    fig.savefig(out/"reward_switch.png",dpi=160)
    plt.close(fig)


def render(run, out, window):
    setup = json.loads((run/"setup.json").read_bytes())
    cfg = load_run_config(setup)
    workers = setup["workers"]
    logs = [log_rows(run/"training.jsonl")]
    logs.extend(log_rows(run/"ranks"/f"rank{i}"/"training.jsonl") for i in range(1, workers))
    n = min(map(len, logs))
    if not n or window < 1:
        raise ValueError("Need training observations and a positive smoothing window")
    start = setup.get("warm_start", {}).get("iteration", 0)
    it = np.arange(start+1, start+n+1)
    if any(log[0]["iteration"]!=it[0] or log[n-1]["iteration"]!=it[-1] for log in logs):
        raise ValueError("Training logs must have the same start and match the setup")
    physical = np.array([row["reward"] for row in logs[0][:n]])
    failures = np.array([row["terminal_fraction"] for row in logs[0][:n]])
    imagined = None
    imagined_pool = "equal rank means of valid reference steps"
    if cfg.algo.method == "sm":
        # The collector all-reduces physical metrics. Model rewards are local means
        # across valid imagined reference steps, then averaged across the workers here.
        imagined = np.array([[row["policy"] for row in log[:n]] for log in logs], dtype=float).mean(0)
        if any("imagined_surviving_reward" in row for row in logs[0][:n]):
            imagined = np.array([row.get("imagined_surviving_reward") for row in logs[0][:n]],dtype=float)
            imagined_pool = "global survival-weighted conditional reward"
    branch_names = tuple(k for k in ("robot", "human") if k in setup["before"])
    sources = [r["source"] for r in setup["heldout"]]
    horizon = cfg.eval.eval_steps
    evaluations = {start: setup["repeat_before"]}
    for path in sorted(run.glob("eval-*.json")):
        iteration = int(path.stem.split("-")[-1])
        if iteration > it[-1] or iteration <= start:
            continue
        result = json.loads(path.read_bytes())
        if result["horizon"] != horizon:
            raise ValueError(f"Evaluation horizon differs in {path}")
        evaluations[iteration] = result["after"]
    heldout = {}
    for iteration, trials in evaluations.items():
        point = {}
        for branch in branch_names:
            episodes = [trial[branch]["episodes"] for trial in trials]
            if any([e["clip"] for e in trial] != sources for trial in episodes):
                raise ValueError(f"Different held-out references at iteration {iteration}")
            flat = [e for trial in episodes for e in trial]
            point[branch] = dict(mean_return=float(np.mean([e["return_sum"] for e in flat])),
                                 seconds=float(np.mean([e["steps"] for e in flat])*.02),
                                 complete=[sum(e["finished"] for e in trial) for trial in episodes])
        heldout[iteration] = point

    plt.rcParams.update({"font.family":["Noto Sans CJK JP", "DejaVu Sans"], "font.size":10,
                         "axes.unicode_minus":False, "axes.spines.top":False, "axes.spines.right":False,
                         "axes.edgecolor":"#c3ccd1", "xtick.color":"#354651", "ytick.color":"#354651",
                         "legend.frameon":False, "savefig.facecolor":"white"})
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.2), sharex=True)
    fig.subplots_adjust(left=.076, right=.978, bottom=.108, top=.84, wspace=.20, hspace=.46)
    fig.text(.075, .945, "天工全身跟踪训练", fontsize=23, weight="bold", color="#182c37")
    label = f"接续起点 {start:,} 轮" if start else "从初始策略开始"
    fig.text(.076, .897, f"{setup['gpu']}  ·  {workers} 个训练进程  ·  50 Hz  ·  {label}  ·  截至第 {it[-1]:,} 轮",
             fontsize=11, color="#46606a")
    teal, orange, blue = "#087b71", "#aa5129", "#37589b"
    def curve(ax, y, color, label):
        ax.plot(it, y, color=color, alpha=.17, lw=.55, rasterized=True)
        ax.plot(it, moving_mean(y, window), lw=1.9, color=color, label=label)
    train, fall, evaluation, duration = axes.flat
    curve(train, physical, teal, "物理")
    if imagined is not None:
        curve(train, imagined, orange, "想象")
    curve(fall, failures, blue, "物理")
    train.legend(loc="best", ncols=2)
    fall.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
    eval_it = list(heldout)
    for branch, label, color, marker, style in zip(branch_names, ("天工编码器","人侧编码器"),
                                                  (teal, orange), ("o","x"), ("-","--")):
        for ax, key in ((evaluation, "mean_return"), (duration, "seconds")):
            ax.plot(eval_it, [v[branch][key] for v in heldout.values()], color=color, linestyle=style,
                    lw=1.5, markersize=6, marker=marker, markerfacecolor="none", label=label)
    evaluation.legend(loc="best")
    duration.axhline(.02*horizon, color="#849399", lw=1, ls=":")
    duration.set_ylim(0, .02*horizon*1.09)
    for ax, title, unit in zip(axes.flat,
            ("训练单步奖励", "训练中触发跌倒的转移比例", "固定留出回放的累计奖励", "固定留出回放的平均持续时间"),
            ("奖励 / 控制步", "触发比例", "每段累计奖励", "秒")):
        ax.set_title(title, loc="left", fontsize=13, weight="bold", color="#192f39", pad=8)
        ax.set_ylabel(unit)
        ax.grid(axis="y", color="#dbe3e6", lw=.75)
        ax.set_axisbelow(True)
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.xaxis.set_major_locator(MaxNLocator(5, integer=True))
        ax.set_xlim(start, it[-1])
    for ax in axes[1]:
        ax.set_xlabel("训练轮次")
    fig.text(.076, .023, f"上排为逐轮记录及向后 {window} 轮均值。下排每点取 {len(sources)} 个固定源和全部重复的均值，回放上限为 {horizon*.02:g} 秒。",
             fontsize=9, color="#49616c")
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out/"reward_curves.png", dpi=160)
    plt.close(fig)
    plot_logged_terms(logs[0][:n],out)
    def endpoints(values):
        actual = values[np.isfinite(values)]
        if not len(actual):
            return None
        return dict(first=float(actual[:window].mean()), last=float(actual[-window:].mean()))
    summary = dict(iteration=int(it[-1]), start_iteration=start, physical_steps=logs[0][n-1]["phys"],
                   cumulative_physical_steps=logs[0][n-1].get("cumulative_phys",logs[0][n-1]["phys"]), workers=workers, window=window,
                   physical=endpoints(physical), imagined=None if imagined is None else endpoints(imagined),
                   fall_rate=endpoints(failures), imagined_aggregation=imagined_pool,
                   heldout=heldout)
    (out/"curve_summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--window", type=int, default=100)
    parser.add_argument("--components", type=Path, help="Optional paired physical replay term summaries")
    parser.add_argument("--previous-run", type=Path, help="Show both physical reward series at a warm-start boundary")
    args = parser.parse_args()
    render(args.run, args.out, args.window)
    if args.components:
        plot_positions(args.components, args.out)
    if args.previous_run:
        plot_switch(args.previous_run, args.run, args.out, args.window)
