
graph = {
    'A': [('B', 1), ('C', 4)],
    'B': [('D', 2), ('E', 5)],
    'C': [('E', 1)],
    'D': [('G', 5)],
    'E': [('G', 2)],
    'G': []
}

h = {'A': 5, 'B': 4, 'C': 2, 'D': 5, 'E': 1, 'G': 0}

nodes = [[5, 0, 'A']]
parent = {'A': None}
cost = {'A': 0}
visited = []

while nodes:

    best = 0

    for i in range(len(nodes)):
        if nodes[i][0] < nodes[best][0]:
            best = i

    current = nodes.pop(best)

    f = current[0]
    g = current[1]
    node = current[2]

    if g != cost[node]:
        continue

    visited.append(node)
    print("Visited:", node)

    if node == 'G':
        break

    for neighbour, weight in graph[node]:

        new_cost = g + weight

        if neighbour not in cost or new_cost < cost[neighbour]:

            cost[neighbour] = new_cost
            parent[neighbour] = node

            new_f = new_cost + h[neighbour]

            nodes.append([new_f, new_cost, neighbour])

# Find the path
if 'G' in visited:

    path = []
    node = 'G'

    while node is not None:
        path.append(node)
        node = parent[node]

    path.reverse()

    print("\nGoal Reached!")
    print("Shortest Path:", path)
    print("Total Cost:", cost['G'])

else:
    print("No Path Found")
