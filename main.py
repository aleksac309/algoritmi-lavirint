import pygame
import heapq
from collections import deque

# ============ CONFIG ============
CELL = 40
ROWS, COLS = 20, 20
WIDTH, HEIGHT = COLS * CELL, ROWS * CELL
FPS = 60

WHITE = (245,245,245)
BLACK = (0,0,0)
BLUE = (80,150,255)
YELLOW = (255,220,120)
GREEN = (80,200,120)
ORANGE = (255,165,0)
RED = (220,60,60)
GRAY = (180,180,180)

# ============ MAZE ============
# 0 = empty, 1 = wall
maze = [
    ["S",0,1,0,0,0,1,0,0,0,1,0,0,0,1,0,0,0,0,0],
    [0,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,1,1,0],
    [1,0,0,0,1,0,0,0,1,0,0,0,1,0,0,0,0,0,1,0],
    [1,1,1,0,1,1,1,0,1,1,1,0,1,1,1,1,1,0,1,0],
    [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0],

    [0,1,1,1,1,1,0,1,1,1,1,1,0,1,1,0,1,1,1,0],
    [0,1,0,0,0,1,0,0,0,0,0,1,0,0,1,0,0,0,1,0],
    [0,1,0,1,0,1,1,1,1,1,0,1,1,0,1,1,1,0,1,0],
    [0,0,0,1,0,0,0,0,0,1,0,0,0,0,0,0,1,0,0,0],
    [1,1,0,1,1,1,1,1,0,1,1,1,1,1,1,0,1,1,1,0],

    [0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,1,0],
    [0,1,1,1,1,1,0,1,1,1,1,1,1,1,1,1,1,0,1,0],
    [0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0],
    [0,1,0,1,1,1,1,1,1,1,1,1,1,1,1,0,1,1,1,0],
    [0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0],

    [1,1,1,1,1,1,1,1,1,0,1,1,1,0,1,1,1,1,1,0],
    [0,0,0,0,0,0,0,1,0,0,0,1,0,0,0,0,0,0,1,0],
    [0,1,1,1,1,1,0,1,0,1,0,1,0,1,1,1,1,0,1,0],
    [0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0],
    [1,1,1,1,1,1,1,1,0,1,1,1,1,1,1,1,1,1,1,"G"]
]

def find(val):
    for r in range(ROWS):
        for c in range(COLS):
            if maze[r][c] == val:
                return (r, c)

START = find("S")
GOAL  = find("G")

# ============ HELPERS ============
def neighbors(r, c):
    for dr, dc in [(0,1),(1,0),(0,-1),(-1,0)]:
        nr, nc = r + dr, c + dc
        if 0 <= nr < ROWS and 0 <= nc < COLS:
            if maze[nr][nc] != 1:
                yield (nr, nc)

def heuristic(a, b):
    return abs(a[0]-b[0]) + abs(a[1]-b[1])

def reconstruct(came_from, goal):
    path = []
    cur = goal
    while cur in came_from and came_from[cur] is not None:
        path.append(cur)
        cur = came_from[cur]
    return path

# =========================================================
#  ALL ALGORITHMS SHARE THE SAME FUNCTION SIGNATURE
# =========================================================
#
# step_fn(state) -> None
#
# state = {
#   "open": data structure (queue / stack / heap),
#   "frontier": set(),
#   "visited": set(),
#   "came_from": dict(),
#   "done": bool,
#   "path": list,
#   (A* only) "g": dict
# }
#
# =========================================================

def bfs_step(state):
    if state["done"] or not state["open"]:
        return

    current = state["open"].popleft()
    state["frontier"].discard(current)
    state["visited"].add(current)

    if current == GOAL:
        state["done"] = True
        state["path"] = reconstruct(state["came_from"], GOAL)
        return

    for n in neighbors(*current):
        if n in state["visited"] or n in state["frontier"]:
            continue
        state["came_from"][n] = current
        state["open"].append(n)
        state["frontier"].add(n)


def dfs_step(state):
    if state["done"] or not state["open"]:
        return

    current = state["open"].pop()
    state["frontier"].discard(current)
    state["visited"].add(current)

    if current == GOAL:
        state["done"] = True
        state["path"] = reconstruct(state["came_from"], GOAL)
        return

    for n in neighbors(*current):
        if n in state["visited"] or n in state["frontier"]:
            continue
        state["came_from"][n] = current
        state["open"].append(n)
        state["frontier"].add(n)


def astar_step(state):
    if state["done"] or not state["open"]:
        return

    _, current = heapq.heappop(state["open"])
    state["frontier"].discard(current)
    state["visited"].add(current)

    if current == GOAL:
        state["done"] = True
        state["path"] = reconstruct(state["came_from"], GOAL)
        return

    for n in neighbors(*current):
        if n in state["visited"]:
            continue

        g_new = state["g"][current] + 1
        if n not in state["g"] or g_new < state["g"][n]:
            state["g"][n] = g_new
            f = g_new + heuristic(n, GOAL)
            heapq.heappush(state["open"], (f, n))
            state["came_from"][n] = current
            state["frontier"].add(n)

# ============ STATE FACTORY ============
def new_state(algo):
    s = {
        "visited": set(),
        "frontier": set([START]),
        "came_from": {START: None},
        "done": False,
        "path": []
    }

    if algo == "BFS":
        s["open"] = deque([START])
    elif algo == "DFS":
        s["open"] = [START]
    else:  # A*
        s["open"] = []
        heapq.heappush(s["open"], (0, START))
        s["g"] = {START: 0}

    return s

STEP_FN = {
    "BFS": bfs_step,
    "DFS": dfs_step,
    "A*":  astar_step
}

# ============ PYGAME ============
pygame.init()
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Maze Search – BFS / DFS / A* (Step-by-step)")
clock = pygame.time.Clock()
font = pygame.font.SysFont(None, 24)

algo = "BFS"
state = new_state(algo)

def draw():
    screen.fill(WHITE)

    for r in range(ROWS):
        for c in range(COLS):
            rect = pygame.Rect(c*CELL, r*CELL, CELL, CELL)

            if maze[r][c] == 1:
                pygame.draw.rect(screen, BLACK, rect)
            elif (r,c) in state["visited"]:
                pygame.draw.rect(screen, BLUE, rect)
            elif (r,c) in state["frontier"]:
                pygame.draw.rect(screen, YELLOW, rect)

            pygame.draw.rect(screen, GRAY, rect, 1)

    for r,c in state["path"]:
        pygame.draw.rect(
            screen, GREEN,
            (c*CELL+8, r*CELL+8, CELL-16, CELL-16)
        )

    sr, sc = START
    gr, gc = GOAL
    pygame.draw.rect(screen, ORANGE, (sc*CELL, sr*CELL, CELL, CELL))
    pygame.draw.rect(screen, RED, (gc*CELL, gr*CELL, CELL, CELL))

    label = font.render(f"{algo}", True, BLACK)
    screen.blit(label, (10, 10))

    pygame.display.flip()

# ============ MAIN LOOP ============
pygame.key.set_repeat(200, 50)

running = True
while running:
    clock.tick(FPS)

    for e in pygame.event.get():
        if e.type == pygame.QUIT:
            running = False

        if e.type == pygame.KEYDOWN:
            if e.key == pygame.K_ESCAPE:
                running = False

            if e.key == pygame.K_SPACE:
                STEP_FN[algo](state)

            if e.key == pygame.K_1:
                algo = "BFS"
                state = new_state(algo)

            if e.key == pygame.K_2:
                algo = "DFS"
                state = new_state(algo)

            if e.key == pygame.K_3:
                algo = "A*"
                state = new_state(algo)

    draw()

pygame.quit()

