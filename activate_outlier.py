import torch 

torch.manual_seed(123)
T, d = 8, 64

X = torch.randn(T, d) * 0.5
outlier_dims = [7, 23, 51]

for j in outlier_dims:
    X[:, j] += torch.tensor([900., 850., 1020., 780., 1100., 830., 960., 1010.])
X[0, outlier_dims] += 800

torch.set_printoptions(precision = 1, sci_mode = False, linewidth = 200)

per_channel = X.abs().amax(dim = 0)
order = per_channel.argsort(descending = True)
print("Top-8 channels (channel, amax):")
for j in order[:8].tolist():
    print(f" dim{j:3d}: {per_channel[j]:8.1f}")
print(f" median of other channels: {per_channel.median():.2f}")
print(f" max/median ratio： {(per_channel.max()/per_channel.median()):.0f}x")

per_token = X.abs().amax(dim = 1)
print("\n max abs in every token")
print(per_token)

print(f"\n {X[:, outlier_dims]}")

gamma = torch.ones(d)
X_hat = X / X.pow(2).mean(dim = -1, keepdim = True).sqrt() * gamma
X_hat = X / X.pow(2).mean(dim=-1, keepdim=True).sqrt() * gamma
print("\nRMSNorm 后, 离群通道的值 (趋近常数):")
print(X_hat[:, outlier_dims].mean(dim=0))
print("标准差 (越小越说明变成了常数偏置):", X_hat[:, outlier_dims].std(dim=0))

#quantity
def quant_sym(w, bits = 8, group = 64):
    s = w.reshape(-1, group).abs().amax(1, keepdim = True) / (2 ** (bits - 1) - 1)
    q = (w.reshape(-1, group) / s).round().clamp(-2 ** (bits - 1), 2 ** (bits - 1) - 1)
    return q.to(torch.int8), s

def dequant_sym(q, s, group = 64):
    return (q.float().reshape(-1, group) * s).reshape(-1)