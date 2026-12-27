package org.mikita.math.function.loss;

import org.mikita.math.vector.Vector;

public interface LossFunction {

    double compute(Vector expected, Vector actual);

    double compute(double expected, double actual);

    double derivative(double expected, double actual);
}
