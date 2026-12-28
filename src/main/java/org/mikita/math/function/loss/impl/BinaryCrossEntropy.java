package org.mikita.math.function.loss.impl;

import org.mikita.math.function.loss.LossFunction;
import org.mikita.math.vector.Vector;

public class BinaryCrossEntropy implements LossFunction {

    public double compute(Vector expected, Vector actual) {
        double totalLoss = 0.0;
        double eps = 1e-15;
        int outputSize = actual.getDimensions();

        for (int i = 0; i < outputSize; i++) {
            double y = expected.get(i);
            double a = Math.max(eps, Math.min(1.0 - eps, actual.get(i)));
            totalLoss -= compute(y, a);
        }
        return totalLoss / outputSize;
    }

    public double compute(double expected, double actual) {
        return expected * Math.log(actual) + (1.0 - expected) * Math.log(1.0 - actual);
    }

    public double derivative(double expected, double actual) {
        actual = normalize(actual);
        return -(expected / actual) + ((1.0 - expected) / (1.0 - actual));
    }

    private double normalize(double value) {
        double eps = 1e-15;
        return Math.max(eps, Math.min(1.0 - eps, value));
    }
}
