package io.github.mikitazadarozhny.netz4j.math.function.activation.impl;

import io.github.mikitazadarozhny.netz4j.math.function.activation.ActivationFunction;
import io.github.mikitazadarozhny.netz4j.math.vector.Vector;

public class ReLu implements ActivationFunction {

    @Override
    public Vector compute(Vector vector) {
        int n = vector.getDimensions();
        double[] values = new double[n];

        for (int i = 0; i < n; i++) {
            values[i] = Math.max(0, vector.get(i));
        }

        return Vector.of(values);
    }

    @Override
    public double derivative(Vector vector, int index) {
        double value = vector.get(index);
        return value <= 0 ? 0 : 1;
    }
}
