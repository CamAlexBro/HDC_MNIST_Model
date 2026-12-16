import csv
import random as rand

HV_DIM = 1024
basis = [0 for _ in range(HV_DIM)]
for i in range(HV_DIM // 2):
    basis[i] = 1

for i in basis:
    print(i)

with open('Basis_Hypervectors.csv', 'w', newline= '') as csvfile:
    writer = csv.writer(csvfile)

    for i in range(784):
        new_basis = basis.copy()
        rand.shuffle(new_basis)
        writer.writerow(new_basis)
