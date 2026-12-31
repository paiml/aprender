# aprender-physics

Pure-Rust articulated rigid-body physics engine with Featherstone spatial algebra and dynamics.

Part of the [Aprender](https://github.com/paiml/aprender) monorepo.

## Modules

| Module | Purpose |
|--------|---------|
| `spatial` | 3D vectors (`Vec3`), rotations (`Mat3`, `Quat`), Plücker transforms (`Xform`), spatial vectors/matrices/inertia |
| `model` | Articulated body, joint, geometry, site, tendon, actuator, and sensor definitions (`PhysicsModel`, `PhysicsModelBuilder`) |
| `state` | Generalized coordinates, velocities, forces, and contact state (`PhysicsState`, `Contact`) |
| `dynamics` | Forward kinematics (`FK`), CRBA, RNE, ABA, Cholesky solver, actuator forces, energy calculation, and time stepping (symplectic Euler and Lie-group RK4) |
| `error` | Typed physics error handling (`PhysicsError`, `PhysicsResult`) |

## Install

```bash
cargo add aprender-physics
```

```toml
[dependencies]
aprender-physics = "0.83"
```

## Links

- [Monorepo](https://github.com/paiml/aprender)
- [Crate source](https://github.com/paiml/aprender/tree/main/crates/aprender-physics)
- [Documentation](https://docs.rs/aprender-physics)
- [Crates.io](https://crates.io/crates/aprender-physics)

## License

MIT License — see [LICENSE](https://github.com/paiml/aprender/blob/main/LICENSE).
