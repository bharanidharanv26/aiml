
import math

board = [' '] * 9

# Display board
def print_board():
    for i in range(0, 9, 3):
        print(board[i], '|', board[i+1], '|', board[i+2])
        if i < 6:
            print('--+---+--')

# Check winner
def check_winner(player):
    win = [
        [0,1,2], [3,4,5], [6,7,8],
        [0,3,6], [1,4,7], [2,5,8],
        [0,4,8], [2,4,6]
    ]

    for a, b, c in win:
        if board[a] == board[b] == board[c] == player:
            return True
    return False

# Minimax algorithm
def minimax(maximize):

    if check_winner('O'):
        return 1
    if check_winner('X'):
        return -1
    if ' ' not in board:
        return 0

    if maximize:
        best = -math.inf

        for i in range(9):
            if board[i] == ' ':
                board[i] = 'O'
                score = minimax(False)
                board[i] = ' '
                best = max(best, score)

        return best

    else:
        best = math.inf

        for i in range(9):
            if board[i] == ' ':
                board[i] = 'X'
                score = minimax(True)
                board[i] = ' '
                best = min(best, score)

        return best

# Computer move
def computer_move():
    best = -math.inf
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

# Main program
print("TIC-TAC-TOE USING MINIMAX")
print("You are X")
print("Computer is O")

while True:
    print_board()

    player = int(input("Enter position (1-9): ")) - 1

    if player < 0 or player > 8 or board[player] != ' ':
        print("Invalid move!")
        continue

    board[player] = 'X'

    if check_winner('X'):
        print_board()
        print("You Win!")
        break

    if ' ' not in board:
        print_board()
        print("Match Draw!")
        break

    computer_move()

    if check_winner('O'):
        print_board()
        print("Computer Wins!")
        break

    if ' ' not in board:
        print_board()
        print("Match Draw!")
        break
