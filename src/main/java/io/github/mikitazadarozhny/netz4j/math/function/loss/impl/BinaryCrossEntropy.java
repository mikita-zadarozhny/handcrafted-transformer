package io.github.mikitazadarozhny.netz4j.math.function.loss.impl;

import io.github.mikitazadarozhny.netz4j.math.function.activation.ActivationFunction;
import io.github.mikitazadarozhny.netz4j.math.function.activation.impl.Sigmoid;
import io.github.mikitazadarozhny.netz4j.math.function.loss.LossFunction;
import io.github.mikitazadarozhny.netz4j.math.vector.Vector;

public class BinaryCrossEntropy implements LossFunction {

    @Override
    public Vector gradient(Vector expected, Vector z, Vector a) {
        int size = a.getDimensions();
        double[] gradient = new double[size];
        for (int i = 0; i < size; i++) {
            gradient[i] = (a.get(i) - expected.get(i)) / size;
        }
        return Vector.of(gradient);
    }

    @Override
    public boolean supports(ActivationFunction outputActivation) {
        return outputActivation instanceof Sigmoid;
    }

    @Override
    public double compute(Vector expected, Vector actual) {
        int outputSize = actual.getDimensions();
        if (outputSize == 0 || expected.getDimensions() != outputSize) {
            throw new IllegalArgumentException("Expected and actual vectors must have the same non-zero dimensions.");
        }

        double totalLoss = 0.0;

        for (int i = 0; i < outputSize; i++) {
            totalLoss -= compute(expected.get(i), actual.get(i));
        }
        return totalLoss / outputSize;
    }

    private double compute(double expected, double actual) {
        actual = clamp(actual);
        return expected * Math.log(actual) + (1.0 - expected) * Math.log(1.0 - actual);
    }

    @Override
    public double derivative(double expected, double actual) {
        actual = clamp(actual);
        return -(expected / actual) + ((1.0 - expected) / (1.0 - actual));
    }

    private double clamp(double value) {
        double eps = 1e-15;
        return Math.clamp(value, eps, 1.0 - eps);
    }
}
