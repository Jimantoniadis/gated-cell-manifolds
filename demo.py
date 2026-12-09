"""Run with: python demo.py"""
from gcm_reference import CompiledRBF, Example, GatedCellManifold


def main() -> None:
    # A tiny 1-D illustration: three concepts at x=0, 1, 2.
    cases = [Example("warm", (0.0,), 1.0),
             Example("neutral", (1.0,), 0.0),
             Example("cool", (2.0,), -1.0)]
    base = lambda x: 0.0
    model = GatedCellManifold(base, sigma=0.5, radius=1.0)
    print("Gated Cell Manifold teaching toy (frozen base f0(x)=0)")
    for item in cases:
        before = model.predict(item.address)
        err = model.fit_one(item)
        print(f"fit {item.concept:7s} at x={item.address[0]:.1f}: "
              f"before={before:+.4f}, target={item.target:+.1f}, "
              f"base residual={err:+.4f}; old weights unchanged")
    print("\n poles / frozen gate coefficients:")
    for x, w in zip(model.centers, model.weights):
        print(f"  center={x[0]:.1f}  weight={w:+.6f}")
    print("\nprobe predictions (memory contribution is exactly zero outside radius):")
    for x in (0.0, 0.5, 1.0, 1.5, 2.0, 5.0):
        print(f"  x={x:3.1f}  code={tuple(round(a, 4) for a in model.encode((x,)))} "
              f"prediction={model.predict((x,)):+.6f}")

    compiled = CompiledRBF.compile(model)
    print("\nseparate direct Gaussian RBF (targets each gate's own pole response):")
    print("  beta=" + ", ".join(f"{b:+.6f}" for b in compiled.coefficients))
    for x in (0.0, 0.5, 1.0, 1.5, 2.0):
        print(f"  x={x:3.1f}  compiled={compiled.predict((x,)):+.6f} "
              f"gate={model.predict((x,)):+.6f}")

    before = model.predict((0.0,))
    model.withdraw("warm")
    after = model.predict((0.0,))
    print(f"\nwithdraw warm (survivors frozen; no replay): prediction at x=0 changed "
          f"{before:+.6f} -> {after:+.6f}; active poles={len(model.centers)}")


if __name__ == "__main__":
    main()
