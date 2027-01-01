package io.github.mikitazadarozhny.netz4j.math.function.activation.impl;

import io.github.mikitazadarozhny.netz4j.math.function.activation.ActivationFunction;
import io.github.mikitazadarozhny.netz4j.math.vector.Vector;

public class Sigmoid implements ActivationFunction {

    @Override
    public Vector compute(Vector vector) {
        int n = vector.getDimensions();
        double[] values = new double[n];

        for (int i = 0; i < n; i++) {
            values[i] = compute(vector.get(i));
        }

        return Vector.of(values);
    }

    private double compute(double value) {
        return 1.0 / (1.0 + Math.exp(-value));
    }

    @Override
    public double derivative(Vector vector, int index) {
        double value = vector.get(index);
        return compute(value) * (1.0 - compute(value));
    }
}
