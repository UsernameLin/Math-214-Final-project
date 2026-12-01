import numpy as np
import random
import csv
#run source .venv/bin/active if no numpy already installed
cars = []
with open("data.csv", newline="", encoding="utf-8-sig") as csvfile:
    reader = csv.reader(csvfile)

    headers = next(reader)
    print(headers)
    for parts in reader:
        if not parts:
            continue

        try:
            car = {
                "id": parts[0],
                "age": int(parts[2]),
                "mileage_k": float(parts[4]),
                "price": float(parts[5].replace("$", "").replace(",", "").strip()),
                "set": parts[6].lower().strip()
                
            }
        except (ValueError, IndexError):
            continue

        if car["price"] > 0 and car["mileage_k"] >= 0:
            cars.append(car)


print(f"{len(cars)} usable cars")
print(cars)
# finish extracting data from csv

#start building prediction model

train = [c for c in cars if c["set"] == "train"]
test = [c for c in cars if c["set"] == "test"]
ids = [c["id"] for c in cars]

if not train or not test:
    raise SystemExit("Need at least one train car and one test car.")
print(f"{len(train)} training cars, {len(test)} test cars\n")

with open("train_ids.csv", "w") as f:
    f.write("listing_id\n" + "\n".join(sorted(c["id"] for c in train)) + "\n")
with open("test_ids.csv", "w") as f:
    f.write("listing_id\n" + "\n".join(sorted(c["id"] for c in test)) + "\n")

#set up A matrices for models
b = np.array([c["price"] for c in train])
ones = np.ones(len(train))
mileage = np.array([c["mileage_k"] for c in train])
age = np.array([c["age"] for c in train], dtype=float)

models = {
    "Mileage only": (np.column_stack([ones, mileage]), ["intercept", "mileage_k"]),
    "Age only": (np.column_stack([ones, age]), ["intercept", "age"]),
    "Mileage + age": (np.column_stack([ones, mileage, age]), ["intercept", "mileage_k", "age"]),
}

c0 = train[0]
print(f"Example car {c0['id']}: row of A = [1, {c0['mileage_k']:.3f}, {c0['age']}], "
      f"b entry = {c0['price']:.0f}\n")

np.set_printoptions(suppress=True, precision=3, linewidth=120)
coefs = {}
#calculate least squares solution to all models
for name, (A, names) in models.items():
    AtA = A.T @ A
    Atb = A.T @ b
    x = np.linalg.solve(AtA, Atb)  # solver, no explicit inverse
    coefs[name] = x

    print(f"=== {name} ===")
    print("A^T A =\n", AtA)
    print("A^T b =", Atb)
    for n, v in zip(names, x):
        print(f"  {n:10s} = {v:.4f}")
    r = b - A @ x
    print(f"  max |A^T r| = {np.abs(A.T @ r).max():.2e}  (should be ~0)\n")


# Display the combined model's 3x3 system

A = models["Mileage + age"][0]

AtA = A.T @ A
Atb = A.T @ b

print("\n3x3 NORMAL EQUATION SYSTEM")

print("A^T A:")
print(np.round(AtA, 3))

print("\nA^T b:")
print(np.round(Atb, 3))

print("\nThe numerical system:")

for i in range(3):
    print(
        f"{AtA[i,0]:.3f}x1 + "
        f"{AtA[i,1]:.3f}x2 + "
        f"{AtA[i,2]:.3f}x3 = "
        f"{Atb[i]:.3f}"
    )

print("\nSolution:")
x = np.linalg.solve(AtA, Atb)
print(x)

#predictions for every car, labeled by ID 
with open("predictions.csv", "w") as f:
    f.write("listing_id,set,asking_price,pred_mileage_only,pred_age_only,pred_combined\n")
    for c in cars:
        p1 = coefs["Mileage only"] @ [1, c["mileage_k"]]
        p2 = coefs["Age only"] @ [1, c["age"]]
        p3 = coefs["Mileage + age"] @ [1, c["mileage_k"], c["age"]]
        f.write(f"{c['id']},{c['set']},{c['price']:.2f},{p1:.2f},{p2:.2f},{p3:.2f}\n")
print("Saved predictions.csv")