
# Tic-Tac-Toe using Minimax

board = [' '] * 9

# Display board
def display():
    for i in range(0, 9, 3):
        print(board[i], '|', board[i+1], '|', board[i+2])
        print('--+---+--')

# Check winner  
def winner():
    lines = [
        [0,1,2], [3,4,5], [6,7,8],
        [0,3,6], [1,4,7], [2,5,8],
        [0,4,8], [2,4,6]
    ]

    for a, b, c in lines:
        if board[a] == board[b] == board[c] == 'O':
            return 1
        if board[a] == board[b] == board[c] == 'X':
            return -1

    return 0

# Minimax algorithm
def minimax(ai):

    if winner() != 0:
        return winner()

    if ' ' not in board:
        return 0

    if ai:
        best = -2
        for i in range(9):
            if board[i] == ' ':
                board[i] = 'O'
                score = minimax(False)
                board[i] = ' '
                best = max(best, score)
        return best

    else:
        best = 2
        for i in range(9):
            if board[i] == ' ':
                board[i] = 'X'
                score = minimax(True)
                board[i] = ' '
                best = min(best, score)
        return best

# Main program
print("You are X, Computer is O")

while True:

    display()
    p = int(input("Enter position (1-9): ")) - 1

    if p < 0 or p > 8 or board[p] != ' ':
        print("Invalid move!")
        continue

    board[p] = 'X'

    if winner() == -1:
        display()
        print("You Win!")
        break

    if ' ' not in board:
        display()
        print("Draw!")
        break

    best = -2
    move = -1

    for i in range(9):
        if board[i] == ' ':
            board[i] = 'O'
            score = minimax(False)
            board[i] = ' '

            if score > best:
                best = score
                move = i

    board[move] = 'O'

    if winner() == 1:
        display()
        print("Computer Wins!")
        break

    if ' ' not in board:
        display()
        print("Draw!")
        break