package org.mikita.math.function.activation.impl;

import org.mikita.math.function.activation.ActivationFunction;

public class NoOp implements ActivationFunction {

    public double compute(double value) {
        return value;
    }

    public double derivative(double value) {
        return 1;
    }
}
