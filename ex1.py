
# A* Search Algorithm

# Grid
grid = [
    [0, 0, 0],
    [1, 1, 0],
    [0, 0, 0]
]

start = (0, 0)
goal = (2, 2)

# Initialize
nodes = [(4, start)]
cost = {start: 0}
parent = {start: None}

# A* Algorithm
while nodes:
    nodes.sort()
    f, current = nodes.pop(0)

    if current == goal:
        break

    x, y = current

    for dx, dy in [(0,1), (1,0), (0,-1), (-1,0)]:
        nx = x + dx
        ny = y + dy
        next_pos = (nx, ny)

        if 0 <= nx < 3 and 0 <= ny < 3 and grid[nx][ny] == 0:

            new_cost = cost[current] + 1

            if next_pos not in cost or new_cost < cost[next_pos]:
                cost[next_pos] = new_cost
                parent[next_pos] = current

                h = abs(nx - 2) + abs(ny - 2)
                f = new_cost + h

                nodes.append((f, next_pos))

# Find Shortest Path
if goal in parent:
    path = []
    current = goal

    while current is not None:
        path.append(current)
        current = parent[current]

    path.reverse()

    print("Shortest Path:", path)
    print("Total Cost:", cost[goal])
else:
    print("No Path Found")
