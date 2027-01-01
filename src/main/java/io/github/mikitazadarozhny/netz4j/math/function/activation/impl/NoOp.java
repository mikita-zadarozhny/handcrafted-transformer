package io.github.mikitazadarozhny.netz4j.math.function.activation.impl;

import io.github.mikitazadarozhny.netz4j.math.function.activation.ActivationFunction;
import io.github.mikitazadarozhny.netz4j.math.vector.Vector;

public class NoOp implements ActivationFunction {

    @Override
    public Vector compute(Vector vector) {
        int n = vector.getDimensions();
        double[] values = new double[n];

        for (int i = 0; i < n; i++) {
            values[i] = vector.get(i);
        }

        return Vector.of(values);
    }

    @Override
    public double derivative(Vector vector, int index) {
        return 1;
    }
}
