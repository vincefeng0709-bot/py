#该py文件所有内容都不允许作任何修改！

import numpy as np
import time
import tkinter as tk
import random

UNIT = 20
MAZE_H = 25
MAZE_W = 25
MAX_STEPS = 500
START_ROW, START_COL = 23, 23
END_ROW, END_COL = 1, 1

CHEST_REWARDS = {i: 100 for i in range(10)}
CHEST_LOCATIONS = {
    0: (3, 20),
    1: (6, 5),
    2: (6, 18),
    3: (8, 12),
    4: (4, 23),
    5: (12, 8),
    6: (15, 15),
    7: (19, 1),
    8: (20, 19),
    9: (23, 10),
}

RANDOM_CHEST_IDS = [2, 6, 8]
FIXED_CHEST_IDS = [0, 1, 3, 4, 5, 7, 9]

def calc_game_score(steps_used: int,
                    chests_collected: int,
                    reached_goal: bool,
                    timeout: bool) -> float:
    if timeout or not reached_goal:
        return 0.0
    if steps_used > MAX_STEPS:
        return 0.0
    score = (MAX_STEPS - steps_used) * 0.2 + chests_collected * 100.0 + 150.0
    return max(0.0, score)


class Maze(tk.Tk, object):
    def __init__(self, render=True):
        super(Maze, self).__init__()
        self.action_space = ['u', 'd', 'l', 'r']
        self.n_actions = len(self.action_space)
        self.title('maze')
        self.geometry(f'{MAZE_W * UNIT}x{MAZE_H * UNIT}')
        self.render_enabled = render
        if not self.render_enabled:
            self.withdraw()
        self.barrier_cells = set()
        self.chest_widgets = {}
        self.treasure = [0] * 10
        self.chest_initial_positions = {}
        self.custom_reward_fn = None
        self.max_steps = MAX_STEPS
        self.step_count = 0
        self.collected_chests = set()
        self.reached_goal = False
        self.timeout = False
        self.last_info = None
        self.recent_positions = []
        self.visited = set()
        self._build_maze()
        self.canvas.pack()

    def get_agent_pos(self):
        s = self.canvas.coords(self.rect)
        cx = (s[0] + s[2]) / 2
        cy = (s[1] + s[3]) / 2
        row = int(cy // UNIT)
        col = int(cx // UNIT)
        bitmask = sum(1 << cid for cid in sorted(self.collected_chests))
        return f"{row}_{col}_{bitmask}"

    def get_goal_pos(self):
        return END_ROW, END_COL

    def manhattan_to_goal(self, pos=None):
        if pos is None:
            s = self.canvas.coords(self.rect)
            row = int(s[1] // UNIT)
            col = int(s[0] // UNIT)
        else:
            row, col = pos
        gr, gc = self.get_goal_pos()
        return abs(row - gr) + abs(col - gc)

    def chests_collected_count(self):
        return len(self.collected_chests)

    def chests_remaining_count(self):
        return len(self.chest_widgets)

    def set_reward_fn(self, fn):
        self.custom_reward_fn = fn

    def creat_barrier(self, origin, abscissa, ordinate):
        barrier_center = origin + np.array([UNIT * abscissa, UNIT * ordinate])
        half = UNIT / 2
        self.canvas.create_rectangle(
            barrier_center[0] - half, barrier_center[1] - half,
            barrier_center[0] + half, barrier_center[1] + half,
            fill='green'
        )
        self.barrier_cells.add((ordinate, abscissa))

    def _build_maze(self):
        self.canvas = tk.Canvas(
            self, bg='white',
            height=MAZE_H * UNIT,
            width=MAZE_W * UNIT
        )

        for c in range(0, MAZE_W * UNIT, UNIT):
            self.canvas.create_line(c, 0, c, MAZE_H * UNIT)
        for r in range(0, MAZE_H * UNIT, UNIT):
            self.canvas.create_line(0, r, MAZE_W * UNIT, r)

        origin = np.array([UNIT / 2, UNIT / 2])

        for j in (0, MAZE_H - 1):
            for i in range(MAZE_W):
                self.creat_barrier(origin, i, j)
        for i in (0, MAZE_W - 1):
            for j in range(MAZE_H):
                self.creat_barrier(origin, i, j)

        ROW_SPANS = {
            1: [(7, 10), (18, 24)],
            2: [(7, 10), (18, 18), (21, 24)],
            3: [(1, 4), (13, 15), (18, 18), (21, 21)],
            4: [(1, 4), (13, 15), (18, 18), (21, 21)],
            5: [(8, 15), (21, 21)],
            6: [(8, 15), (21, 21)],
            7: [(3, 5), (13, 15), (18, 21)],
            8: [(3, 5), (13, 15), (18, 21)],
            9: [(3, 10), (21, 21)],
            10: [(4, 11), (21, 21)],
            11: [(9, 12), (15, 21)],
            12: [(1, 3), (9, 12), (15, 17)],
            13: [(1, 3), (6, 12), (15, 17)],
            14: [(1, 3), (6, 8), (20, 24)],
            15: [(1, 3), (20, 24)],
            16: [(1, 3), (10, 17), (20, 24)],
            17: [(1, 3), (6, 17)],
            19: [(21, 24)],
            20: [(1, 6), (9, 17), (21, 24)],
            21: [(1, 6), (9, 18), (21, 24)],
            22: [(1, 4), (11, 18)],
            23: [(1, 4), (11, 18)],
        }
        for r, spans in ROW_SPANS.items():
            for c0, c1 in spans:
                for c in range(c0, c1 + 1):
                    self.creat_barrier(origin, c, r)

        agent_center = origin + np.array([UNIT * START_COL, UNIT * START_ROW])
        half_a = UNIT / 2
        self.rect = self.canvas.create_rectangle(
            agent_center[0] - half_a, agent_center[1] - half_a,
            agent_center[0] + half_a, agent_center[1] + half_a,
            fill='black'
        )

        term_center = origin + np.array([UNIT * END_COL, UNIT * END_ROW])
        half_t = UNIT / 2
        self.terminus = self.canvas.create_rectangle(
            term_center[0] - half_t, term_center[1] - half_t,
            term_center[0] + half_t, term_center[1] + half_t,
            fill='red'
        )

    def _spawn_chest(self, cfg_id, r, c, origin):
        self.treasure[cfg_id] = 1
        center = origin + np.array([UNIT * c, UNIT * r])
        half_ch = UNIT / 2

        color = 'purple' if cfg_id in RANDOM_CHEST_IDS else 'gold'

        rect_id = self.canvas.create_rectangle(
            center[0] - half_ch, center[1] - half_ch,
            center[0] + half_ch, center[1] + half_ch,
            fill=color
        )

        text_id = self.canvas.create_text(
            center[0], center[1],
            text=str(CHEST_REWARDS[cfg_id]),
            fill='blue', font=('Arial', 10, 'bold')
        )

        self.chest_widgets[cfg_id] = {
            'pos': (r, c),
            'rect_id': rect_id,
            'text_id': text_id
        }

        self.chest_initial_positions[cfg_id] = (r, c)

    def reset(self):
        self.collected_chests.clear()
        self.reached_goal = False
        self.timeout = False
        self.step_count = 0
        self.recent_positions = []
        self.visited.clear()
        self.chest_initial_positions.clear()

        if self.render_enabled:
            self.update()
            time.sleep(0.01)

        self.canvas.delete(self.rect)
        origin = np.array([UNIT / 2, UNIT / 2])
        agent_center = origin + np.array([UNIT * START_COL, UNIT * START_ROW])
        half_a = UNIT / 2
        self.rect = self.canvas.create_rectangle(
            agent_center[0] - half_a, agent_center[1] - half_a,
            agent_center[0] + half_a, agent_center[1] + half_a,
            fill='black'
        )

        for _, info in list(self.chest_widgets.items()):
            self.canvas.delete(info['rect_id'])
            self.canvas.delete(info['text_id'])
        self.chest_widgets.clear()
        self.treasure = [0] * 10

        fixed_positions = set()
        for cfg_id in FIXED_CHEST_IDS:
            r, c = CHEST_LOCATIONS[cfg_id]

            if (r, c) in self.barrier_cells or (r, c) in [
                (START_ROW, START_COL),
                (END_ROW, END_COL)
            ]:
                continue
            fixed_positions.add((r, c))
            self._spawn_chest(cfg_id, r, c, origin)

        candidates = [
            (r, c)
            for r in range(MAZE_H)
            for c in range(MAZE_W)
            if (r, c) not in self.barrier_cells
               and (r, c) not in fixed_positions
               and (r, c) != (START_ROW, START_COL)
               and (r, c) != (END_ROW, END_COL)
        ]

        if len(candidates) < len(RANDOM_CHEST_IDS):
            raise RuntimeError("可用于随机宝箱的位置不够，请检查迷宫设置。")

        random_positions = random.sample(candidates, len(RANDOM_CHEST_IDS))
        for cfg_id, (r, c) in zip(RANDOM_CHEST_IDS, random_positions):
            self._spawn_chest(cfg_id, r, c, origin)

        return self.get_agent_pos()

    def _make_ctx(self, old_pos, new_pos, action,
                  blocked, picked_id, reached_goal,
                  revisited, cycle, visited_before):
        ctx = {
            "old_pos": old_pos,
            "new_pos": new_pos,
            "action": action,
            "blocked": blocked,
            "picked_id": picked_id,
            "reached_goal": reached_goal,
            "distance_to_goal_before": self.manhattan_to_goal(old_pos),
            "distance_to_goal_after": self.manhattan_to_goal(new_pos),
            "collected_count": self.chests_collected_count(),
            "remaining_count": self.chests_remaining_count(),
            "step_count": self.step_count,
            "revisited_taken_pos": revisited,
            "cycle": cycle,
            "visited_before": visited_before,
            "timeout": self.timeout,
            "max_steps": self.max_steps,
            "remaining_steps": max(0, self.max_steps - self.step_count),
        }
        self.last_info = ctx
        return ctx

    def step(self, action):
        self.step_count += 1
        cur_pos = self.canvas.coords(self.rect)
        cur_r = int(cur_pos[1] // UNIT)
        cur_c = int(cur_pos[0] // UNIT)
        dr, dc = 0, 0
        if action == 0:      
            dr = -1
        elif action == 1:  
            dr = 1
        elif action == 2:  
            dc = -1
        elif action == 3:    
            dc = 1

        tgt_r, tgt_c = cur_r + dr, cur_c + dc
        blocked = (tgt_r < 0 or tgt_r >= MAZE_H or
                   tgt_c < 0 or tgt_c >= MAZE_W or
                   (tgt_r, tgt_c) in self.barrier_cells)

        if not blocked:
            base_action = np.array([UNIT * dc, UNIT * dr])
            self.canvas.move(self.rect, base_action[0], base_action[1])

        new_pos_canvas = self.canvas.coords(self.rect)
        new_r = int(new_pos_canvas[1] // UNIT)
        new_c = int(new_pos_canvas[0] // UNIT)
        new_pos = (new_r, new_c)

        picked_id = None
        for cid, info in list(self.chest_widgets.items()):
            if info['pos'] == new_pos:
                picked_id = cid
                self.collected_chests.add(cid)
                self.canvas.delete(info['rect_id'])
                self.canvas.delete(info['text_id'])
                self.chest_widgets.pop(cid)
                break

        reached_goal = (new_r, new_c) == (END_ROW, END_COL)
        if reached_goal:
            self.reached_goal = True

        self.timeout = (not reached_goal) and (self.step_count >= self.max_steps)

        self.recent_positions.append(new_pos)
        if len(self.recent_positions) > 10:
            self.recent_positions.pop(0)

        was_visited_before = new_pos in self.visited
        self.visited.add(new_pos)

        cycle = (self.recent_positions.count(new_pos) >= 3)
        picked_locs = set(self.chest_initial_positions.values()) - \
                      set(info['pos'] for info in self.chest_widgets.values())
        revisited = new_pos in picked_locs and picked_id is None

        ctx = self._make_ctx(
            (cur_r, cur_c), new_pos,
            action, blocked, picked_id,
            reached_goal, revisited,
            cycle, was_visited_before
        )

        if self.custom_reward_fn is None:
            raise RuntimeError("你的reward函数未设置！请先调用env.set_reward_fn(...)，并确保存在reward.py文件。")
        r = self.custom_reward_fn(self, ctx)
        done = self.timeout or reached_goal
        s_ = 'terminal' if done else self.get_agent_pos()
        return s_, r, done

    def render(self):
        if self.render_enabled:
            time.sleep(0.01)
            self.update()
