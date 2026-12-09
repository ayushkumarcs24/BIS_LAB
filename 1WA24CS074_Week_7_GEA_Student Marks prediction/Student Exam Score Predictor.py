import random
import matplotlib.pyplot as plt

random.seed(42)

# 1. Student Dataset: (Study_Hours 'H', Sleep_Hours 'S', Actual_Marks)
STUDENT_DATA = [
    (2, 6, 50),
    (3, 7, 62),
    (4, 6, 66),
    (5, 8, 82),
    (6, 7, 86),
    (7, 6, 90),
    (8, 7, 98),
    (4, 8, 74),
]

FUNCS = {'+': lambda a, b: a + b, '-': lambda a, b: a - b, '*': lambda a, b: a * b}
TERMS = ['H', 'S', 2, 4, 8, 10]
SYMBOLS = list(FUNCS.keys()) + TERMS


# 2. Gene Expression: Convert linear sequence -> Math Formula
def express(seq):
    def build(idx):
        if idx >= len(seq):
            return '1'
        sym = seq[idx]
        if sym in FUNCS:
            return f"({build(2*idx + 1)} {sym} {build(2*idx + 2)})"
        return str(sym)
    return build(0)


# 3. Fitness Function: Average Error across all students (Lower = Better)
def fitness(expr):
    total_error = 0
    for h, s, actual in STUDENT_DATA:
        pred = eval(expr, {"H": h, "S": s})
        total_error += abs(actual - pred)
    return total_error / len(STUDENT_DATA)


# 4. Run Evolution (60 Generations)
pop = [[random.choice(SYMBOLS if i < 3 else TERMS) for i in range(7)] for _ in range(80)]
error_history = []

for gen in range(60):
    pop.sort(key=lambda seq: fitness(express(seq)))
    best_expr = express(pop[0])
    best_err = fitness(best_expr)
    error_history.append(best_err)

    if best_err == 0:
        break

    # Elitism + Crossover + Mutation
    next_pop = pop[:10]
    while len(next_pop) < 80:
        p1, p2 = random.sample(pop[:15], 2)
        pt = random.randint(1, 6)
        child = p1[:pt] + p2[pt:]
        if random.random() < 0.4:
            idx = random.randint(0, 6)
            child[idx] = random.choice(SYMBOLS if idx < 3 else TERMS)
        next_pop.append(child)
    pop = next_pop

# 5. Print Results & Generate Output Image
best_expr = express(pop[0])
actual_marks = [row[2] for row in STUDENT_DATA]
predicted_marks = [eval(best_expr, {"H": row[0], "S": row[1]}) for row in STUDENT_DATA]
students = [f"S{i+1}\n({row[0]}h, {row[1]}h)" for i, row in enumerate(STUDENT_DATA)]

print(f"Discovered Formula: Marks = {best_expr}")
print(f"Average Prediction Error: {error_history[-1]:.2f} marks")

# Create visual charts
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# Left Graph: Actual vs. GEA Predicted Marks
x = range(len(students))
ax1.bar([i - 0.18 for i in x], actual_marks, width=0.36, label='Actual Marks', color='#1f77b4')
ax1.bar([i + 0.18 for i in x], predicted_marks, width=0.36, label='GEA Predicted Marks', color='#ff7f0e')
ax1.set_xticks(x)
ax1.set_xticklabels(students, fontsize=8)
ax1.set_ylabel('Exam Marks (out of 100)')
ax1.set_title(f'Actual vs. Predicted Marks\nFormula: {best_expr}')
ax1.set_ylim(0, 115)
ax1.legend()
ax1.grid(axis='y', alpha=0.3)

# Right Graph: Learning Curve (Error dropping over generations)
ax2.plot(range(1, len(error_history) + 1), error_history, color='#2ca02c', linewidth=2.5)
ax2.set_xlabel('Generation')
ax2.set_ylabel('Average Error (Marks)')
ax2.set_title('GEA Learning Progress (Error Reduction)')
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('student_score_gea.png', dpi=300)
plt.show()
