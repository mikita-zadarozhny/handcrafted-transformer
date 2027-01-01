package io.github.mikitazadarozhny.netz4j.math.function.activation;

import io.github.mikitazadarozhny.netz4j.math.vector.Vector;

public interface ActivationFunction {

    default Vector compute(Vector vector) {
        int n = vector.getDimensions();
        double[] values = new double[n];

        for (int i = 0; i < n; i++) {
            values[i] = compute(vector.get(i));
        }

        return Vector.of(values);
    }

    double compute(double value);

    double derivative(double value);
}
