def check_age(age):
    if age < 0:
        return "impossible"
    if age < 18:
        return "child"
    if age >= 60:
        return "Senoir"    
    return "adult"

print(check_age(10))
print(check_age(40))
print(check_age(60))
print(check_age(70))