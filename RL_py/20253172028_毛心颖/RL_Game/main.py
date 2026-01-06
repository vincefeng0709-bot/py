import importlib.util
import json
import os
import random
import time
from datetime import datetime
import numpy as np
import matplotlib.pyplot as plt
from maze_env import Maze, calc_game_score
from RL_brain import build_agent

# #--------------------可修改区------------------------
episodes = 120000
eval_interval = 500
eval_episodes = 20
headless = True
delay = 0.0
trail = True
# #--------------------可修改区------------------------

hud = True
weights_in = None
seed = 42
note = ""


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)


def plot_return_curve(return_history):
    fig, ax = plt.subplots()
    ax.set_title('Training Return Curve')
    ax.set_xlabel('Episode')
    ax.set_ylabel('Return (sum of rewards)')
    ax.grid(True)
    ax.plot(return_history, label="Return per Episode")
    ax.legend()
    plt.show()


def load_reward_fn():
    reward_file = "reward.py"
    if not os.path.exists(reward_file):
        raise FileNotFoundError(
            "没找到reward.py啊？ 你确定reward.py确实存在并且且定义了reward(env, ctx)函数吗？")
    spec = importlib.util.spec_from_file_location("reward_module", reward_file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "reward"):
        raise AttributeError("reward.py中没找到名为reward(env, ctx)的函数，速速补充。")
    print(f"你的奖励函数: {reward_file} 加载成功，要开始训练咯~")
    return getattr(mod, "reward")


def make_run_dir():
    run_id = datetime.now().strftime("%m%d_%H%M")
    run_dir = os.path.join("weights", run_id)
    os.makedirs(run_dir, exist_ok=True)
    print(f"本次训练权重将保存到文件夹: {run_dir} 中")
    return run_dir


def run():
    set_seed(seed)
    reward_fn = load_reward_fn()
    run_dir = make_run_dir()

    render = not headless
    env = Maze(render=render)
    env.set_reward_fn(reward_fn)

    agent = build_agent(env.n_actions)
    algo_name = getattr(agent, "algo_name", "RL-agent")
    if weights_in and os.path.exists(weights_in):
        agent.load(weights_in)
        print(f"已加载已有权重: {weights_in}")
    agent.set_eval(False)

    return_history = []

    hud_id = None
    if render and hud:
        hud_id = env.canvas.create_text(
            8, 8, anchor='nw', fill='black',
            font=('Arial', 12, 'bold'),
            text=''
        )

    def update_hud(ep, steps, chests, dist):
        if not (render and hud and hud_id is not None):
            return
        env.canvas.itemconfig(
            hud_id,
            text=f"[TRAIN] EP {ep}/{episodes} | step {steps} "
                 f"| chests {chests} | dist {dist}"
        )

    def center_of_agent():
        x1, y1, x2, y2 = env.canvas.coords(env.rect)
        return (x1 + x2) / 2, (y1 + y2) / 2

    def draw_trail(prev_center, new_center):
        if render and trail:
            x1, y1 = prev_center
            x2, y2 = new_center
            env.canvas.create_line(x1, y1, x2, y2, tags=("trail",))

    def evaluate_agent():
        agent.set_eval(True)
        scores = []
        success_count = 0
        chest_counts = []
        for _ in range(eval_episodes):
            s = env.reset()
            steps = 0
            while True:
                a = agent.choose_action(s)
                s_, r, done = env.step(a)
                steps += 1
                if done:
                    chests = env.chests_collected_count()
                    reached = env.reached_goal
                    timeout = env.timeout
                    score = calc_game_score(
                        steps_used=steps,
                        chests_collected=chests,
                        reached_goal=reached,
                        timeout=timeout
                    )
                    scores.append(score)
                    chest_counts.append(chests)
                    if reached and not timeout:
                        success_count += 1
                    break
                s = s_

        agent.set_eval(False)
        avg_score = float(np.mean(scores)) if scores else 0.0
        success_rate = success_count / eval_episodes if eval_episodes > 0 else 0.0
        avg_chests = float(np.mean(chest_counts)) if chest_counts else 0.0

        metric = success_rate * 1500.0 + avg_score  # 该句为训练中的评估分值权重公式，同学们可修改。
        return avg_score, success_rate, avg_chests, metric

    best_ep_score = float('-inf')
    best_ep_info = None

    best_metric = float('-inf')
    best_eval_info = None
    best_model_path = os.path.join(run_dir, "best_model.json")

    for ep in range(1, episodes + 1):
        s = env.reset()
        if render and trail:
            env.canvas.delete("trail")

        steps = 0
        total_r = 0.0
        collected_positions = set()
        prev_center = center_of_agent()

        while True:
            if render:
                env.render()

            a = agent.choose_action(s)
            s_, r, done = env.step(a)

            steps += 1
            total_r += r

            new_center = center_of_agent()
            draw_trail(prev_center, new_center)
            prev_center = new_center

            info = env.last_info or {}
            if info.get('picked_id') is not None:
                collected_positions.add(info["new_pos"])

            dist = env.manhattan_to_goal()
            update_hud(ep, steps, len(collected_positions), dist)

            agent.learn(s, a, r, 'terminal' if done else s_)
            s = s_

            if render and delay > 0:
                time.sleep(delay)

            if done:
                chests = len(collected_positions)
                reached = env.reached_goal
                timeout = env.timeout
                score = calc_game_score(steps, chests, reached, timeout)

                print(
                    f"[TRAIN] EP {ep}/{episodes} | return={total_r:.1f} "
                    f"| steps={steps} | chests={chests} "
                    f"| goal={'Y' if reached else 'N'} "
                    f"| timeout={'Y' if timeout else 'N'} "
                    f"| score={score:.1f}"
                )

                return_history.append(total_r)

                if score > best_ep_score:
                    best_ep_score = score
                    best_ep_info = {
                        "ep": ep,
                        "steps": steps,
                        "chests": chests,
                        "reached": reached,
                        "timeout": timeout,
                        "score": score
                    }
                break

        if hasattr(agent, "decay_epsilon"):
            agent.decay_epsilon()

        if ep % 1000 == 0:
            epoch_path = os.path.join(run_dir, f"epoch_{ep}.json")
            agent.save(epoch_path)
            print(f"权重已保存: {epoch_path}")

        if ep % eval_interval == 0:
            avg_score, success_rate, avg_chests, metric = evaluate_agent()
            print(
                f"[EVAL] after EP {ep} | avg_score={avg_score:.2f} "
                f"| success_rate={success_rate:.3f} "
                f"| avg_chests={avg_chests:.2f} "
                f"| metric={metric:.2f}"
            )

            if metric > best_metric:
                best_metric = metric
                best_eval_info = {
                    "ep": ep,
                    "avg_score": avg_score,
                    "success_rate": success_rate,
                    "avg_chests": avg_chests,
                    "metric": metric,
                    "eval_episodes": eval_episodes,
                }
                agent.save(best_model_path)
                print(f"[EVAL] 发现更优模型，已保存 best_model: {best_model_path}")

    print("\n训练完成咯！")
    print("单局训练过程中最高得分回合如下：")
    print(best_ep_info)

    if not headless and len(return_history) > 0:
        plot_return_curve(return_history)

    final_path = os.path.join(run_dir, "final_model.json")
    agent.save(final_path)

    try:
        with open(final_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        data["_export_meta"] = {
            "note": note,
            "algo": data.get("algo", algo_name),
            "episodes": episodes,
            "seed": seed,
            "train_best_score": best_ep_score,
            "train_best_info": best_ep_info,
            "eval_best_metric": best_metric,
            "eval_best_info": best_eval_info,
            "eval_interval": eval_interval,
            "eval_episodes": eval_episodes,
        }
        with open(final_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
    except Exception as e:
        print(f"元信息写入失败：{e}")

    print(f"训练的最终模型已保存到了 {final_path}")
    if best_eval_info is not None:
        print(f"基于评估指标选出的最佳模型路径: {best_model_path}")
        print("对应评估信息:", best_eval_info)


if __name__ == "__main__":
    run()
