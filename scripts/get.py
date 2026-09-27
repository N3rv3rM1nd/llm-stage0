class A:
    def __init__(self, a, b):
        self.s = a + b
class B:
    def __init__(self, a, b):
        self.s = a * b
def F(c, a, b):
    temp = c(a, b)
    return temp.s

print(F(A, 1, 2))
print(F(B, 1, 2))
