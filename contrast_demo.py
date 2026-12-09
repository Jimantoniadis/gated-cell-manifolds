"""Contrasting overlap/fidelity example; run with: python -B contrast_demo.py"""
from gcm_reference import CompiledRBF, Example, GatedCellManifold


def main() -> None:
    cases = [Example("north", (0.0,), 1.0),
             Example("middle", (1.0,), 0.4),
             Example("south", (2.0,), -1.0)]
    model = GatedCellManifold(lambda x: 0.0, sigma=0.5, radius=1.35)
    model.fit(cases)
    compiled = CompiledRBF.compile(model)
    print("Contrasting GCM case: sigma=0.5, radius=1.35, frozen base=0")
    print("The three nonzero, distinct gate weights remain frozen:")
    for center, weight in zip(model.centers, model.weights):
        print(f"  pole={center[0]:.1f} weight={weight:+.6f}")
    print("\nAt each pole, retained output sums neighbors; compiler target is that gate's weight:")
    for center, target in zip(model.centers, model.weights):
        print(f"  x={center[0]:.1f} retained={model.predict(center):+.6f} "
              f"one-gate target={target:+.6f}")
    print("\nCompiled RBF coefficients recover one-gate pole targets:")
    for center, gate_weight, coefficient in zip(
            compiled.centers, model.weights, compiled.coefficients):
        print(f"  pole={center[0]:.1f} gate_weight={gate_weight:+.6f} "
              f"compiled_beta={coefficient:+.6f}")
    print("\nComparison: compiled values recover each pole target; retained gates show overlap")
    for x in (0.0, 0.5, 1.0, 1.5, 2.0, 3.35, 3.350001):
        print(f"  x={x:8.6f} gate={model.predict((x,)):+.6f} "
              f"compiled={compiled.predict((x,)):+.6f}")


if __name__ == "__main__":
    main()
