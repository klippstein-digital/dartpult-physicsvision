import pickle, sys, time
import jax, jax.numpy as jnp, numpy as np, optax
import net, data

tag, steps = sys.argv[1], int(sys.argv[2])
nach = len(sys.argv) > 3  # Nachtraining auf den Gewichten des ersten Laufs
sig = 1.6 if tag == "hr" else 1.3
z = np.load(f"/home/claude/pv_data/{tag}{'2' if nach else ''}.npz")
D = {k: z[k] for k in z.files}
n = len(D["im"])
p = jax.tree.map(jnp.asarray, pickle.load(open(f"/home/claude/pv_data/{tag}.pkl", "rb"))) if nach else net.init(1)
opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(optax.warmup_cosine_decay_schedule(2e-4, 1.5e-3 if nach else 3e-3, 100 if nach else 200, steps, 2e-5)))
st = opt.init(p)

@jax.jit
def step(p, st, x, c, H, V):
    (l, aux), g = jax.value_and_grad(net.loss, has_aux=True)(p, x, c, H, V)
    u, st = opt.update(g, st)
    return optax.apply_updates(p, u), st, l, aux

rng = np.random.default_rng(1 if nach else 0); t0 = time.time(); hist = []
for i in range(steps):
    b = np.sort(rng.integers(0, n, 16))
    x, c, ins, tips, X = (D[k][b].copy() for k in ("im", "cls", "inst", "tips", "X"))
    if rng.random() < 0.5:
        x, c, ins = x[:, :, ::-1], c[:, :, ::-1], ins[:, :, ::-1]
        tips[..., 0] = np.where(tips[..., 0] > -900, data.N - 1 - tips[..., 0], tips[..., 0]); X[..., 0] = data.N - 1 - X[..., 0]
    if rng.random() < 0.5:
        x, c, ins = x[:, ::-1], c[:, ::-1], ins[:, ::-1]
        tips[..., 1] = np.where(tips[..., 0] > -900, data.N - 1 - tips[..., 1], tips[..., 1]); X[..., 1] = data.N - 1 - X[..., 1]
    g = rng.uniform(0.8, 1.25, (16, 1, 1, 1)).astype(np.float32)
    H, V = data.targets(c, ins, tips, X, sig)
    p, st, l, aux = step(p, st, jnp.asarray(np.clip(x * g, 0, 255), jnp.float32), jnp.asarray(c, jnp.int32), H, V)
    hist.append(float(l))
    if (i + 1) % 100 == 0:
        print(tag, i + 1, "%.4f" % np.mean(hist[-100:]), [round(float(a), 4) for a in aux], "%.0fs" % (time.time() - t0), flush=True)
        pickle.dump(jax.tree.map(np.asarray, p), open(f"/home/claude/pv_data/{tag}{'_neu' if nach else ''}.pkl", "wb"))
