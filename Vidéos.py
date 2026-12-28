import jax, jax.numpy as jnp

def bouncing_disks(key, T=20, H=64, W=64, n=3, r=6.0):
    k1, k2, k3 = jax.random.split(key, 3)
    lim = jnp.array([H - r, W - r])                                # borne haute du centre (y, x)
    pos = jax.random.uniform(k1, (n, 2), minval=r, maxval=lim)     # positions initiales
    vel = jax.random.uniform(k2, (n, 2), minval=-2.0, maxval=2.0)  # pixels / image
    lum = jax.random.uniform(k3, (n,), minval=0.3, maxval=1.0)     # intensité de chaque disque
    yy, xx = jnp.mgrid[0:H, 0:W]   # Grille de coordonnées
    frames = [] # Images 
    for _ in range(T):
        img = jnp.full((H, W), 0.2) # Grille de pixels nuls
        for i in range(n):
            d2 = (yy - pos[i, 0])**2 + (xx - pos[i, 1])**2   # distance **2 de chaque px au centre du disque
            img = jnp.maximum(img, lum[i] * jax.nn.sigmoid(r**2 - d2)) # Sigmoid=domaine disque *lum représente:disque max:afficher+brillant
        frames.append(img)                          # Séquence i créee
        pos = pos + vel                             # déplacement 
        hors = (pos < r) | (pos > lim)              # détection sortie
        vel = jnp.where(hors, -vel, vel)            # inversion signe vel
        pos = jnp.clip(pos, r, lim)                 # reposition à l'intèrieur
    return jnp.stack(frames)[..., None]             # (T, H, W, 1)

clean = jnp.stack([bouncing_disks(k) for k in jax.random.split(jax.random.PRNGKey(0), 512)])
# clean : (512, 10, 64, 64, 1), il ne reste qu'à appliquer degrade() puis à entraîner

# --- Sauvegarde -------------------------------------------------------------
if __name__ == "__main__":
    import os
    import numpy as np
    import imageio.v3 as iio

    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "videos_synthetiques")
    os.makedirs(out_dir, exist_ok=True)

    arr = np.asarray(clean)                                   # (512, 10, 64, 64, 1), float dans [0, 1]
    np.save(os.path.join(out_dir, "clean.npy"), arr)          # tenseur brut, pour l'entraînement

    u8 = (np.clip(arr[..., 0], 0, 1) * 255).astype(np.uint8)  # (512, 10, 64, 64)
    for i, vid in enumerate(u8):                              # un GIF par vidéo, pour visualiser
        big = vid.repeat(4, axis=1).repeat(4, axis=2)         # agrandi ×4 (256×256)
        iio.imwrite(os.path.join(out_dir, f"video_{i:03d}.gif"), big, duration=100, loop=0)

    print(f"{len(u8)} vidéos sauvegardées dans {out_dir}")
