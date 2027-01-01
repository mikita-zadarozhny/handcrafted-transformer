package io.github.mikitazadarozhny.netz4j.math.function.loss.impl;

import io.github.mikitazadarozhny.netz4j.math.function.activation.ActivationFunction;
import io.github.mikitazadarozhny.netz4j.math.function.activation.impl.SoftMax;
import io.github.mikitazadarozhny.netz4j.math.function.loss.LossFunction;
import io.github.mikitazadarozhny.netz4j.math.vector.Vector;

public class CategoricalCrossEntropy implements LossFunction {

    @Override
    public Vector gradient(Vector expected, Vector z, Vector a) {
        int size = a.getDimensions();
        double[] gradient = new double[size];
        for (int i = 0; i < size; i++) {
            gradient[i] = (a.get(i) - expected.get(i));
        }
        return Vector.of(gradient);
    }

    @Override
    public boolean supports(ActivationFunction outputActivation) {
        return outputActivation instanceof SoftMax;
    }

    @Override
    public double compute(Vector expected, Vector actual) {
        int n = expected.getDimensions();
        double result = 0.0d;

        for (int i = 0; i < n; i++) {
            result -= compute(expected.get(i), actual.get(i));
        }

        return result;
    }

    private double compute(double expected, double actual) {
        actual = clamp(actual);
        return expected * Math.log(actual);
    }

    @Override
    public double derivative(double expected, double actual) {
        actual = clamp(actual);
        return - expected / actual;
    }

    private double clamp(double value) {
        double eps = 1e-15;
        return Math.clamp(value, eps, 1.0 - eps);
    }
}
