package io.github.mikitazadarozhny.netz4j.math.function.loss;

import io.github.mikitazadarozhny.netz4j.math.function.activation.ActivationFunction;
import io.github.mikitazadarozhny.netz4j.math.vector.Vector;

public interface LossFunction {

    default Vector outputGradient(Vector expected, Vector z, Vector a, ActivationFunction activation) {
        int size = a.getDimensions();
        double[] gradient = new double[size];
        for (int i = 0; i < size; i++) {
            gradient[i] = derivative(expected.get(i), a.get(i)) * activation.derivative(z.get(i)) / size;
        }
        return Vector.of(gradient);
    }

    default boolean supports(ActivationFunction outputActivation) {
        return true;
    }

    double compute(Vector expected, Vector actual);

    double compute(double expected, double actual);

    double derivative(double expected, double actual);
}
