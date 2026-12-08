
# A* Search Algorithm

grid = [
    [0, 0, 0],
    [1, 1, 0],
    [0, 0, 0]
]

start = (0, 0)
goal = (2, 2)

nodes = [[4, 0, start]]
parent = {start: None}
cost = {start: 0}

while nodes:

    nodes.sort()
    f, g, current = nodes.pop(0)

    if g != cost[current]:
        continue

    if current == goal:
        break

    x, y = current

    for dx, dy in [(0,1), (1,0), (0,-1), (-1,0)]:

        nx = x + dx
        ny = y + dy
        neighbour = (nx, ny)

        if 0 <= nx < 3 and 0 <= ny < 3 and grid[nx][ny] == 0:

            new_cost = g + 1

            if neighbour not in cost or new_cost < cost[neighbour]:

                cost[neighbour] = new_cost
                parent[neighbour] = current

                h = abs(nx - 2) + abs(ny - 2)
                f = new_cost + h

                nodes.append([f, new_cost, neighbour])

# Find shortest path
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
