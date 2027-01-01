package io.github.mikitazadarozhny.netz4j.math.function.activation.impl;

import io.github.mikitazadarozhny.netz4j.math.function.activation.ActivationFunction;
import io.github.mikitazadarozhny.netz4j.math.vector.Vector;

public class SoftMax implements ActivationFunction {

    @Override
    public Vector compute(Vector vector) {
        int n = vector.getDimensions();

        double max = Double.NEGATIVE_INFINITY;
        for (int i = 0; i < n; i++) {
            max = Math.max(max, vector.get(i));
        }

        double sum = 0;
        double[] values = new double[n];
        for (int i = 0; i < n; i++) {
            double exp = Math.exp(vector.get(i) - max);
            values[i] = exp;
            sum += exp;
        }

        for (int i = 0; i < n; i++) {
            values[i] /= sum;
        }

        return Vector.of(values);
    }

    @Override
    public double derivative(Vector vector, int index) {
        double s = compute(vector).get(index);
        return s * (1.0d - s);
    }
}
