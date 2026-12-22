package org.mikita.transformer.math.matrix;

import org.junit.jupiter.api.Nested;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import tools.jackson.core.type.TypeReference;
import tools.jackson.databind.ObjectMapper;

import java.io.InputStream;
import java.math.BigDecimal;
import java.util.List;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class MatrixMultiplicationTest {

    @Nested
    class ValidCases {

        record ValidMatrixMultiplicationTestCase(String name, BigDecimal[][] first, BigDecimal[][] second, BigDecimal[][] expected) {
            @Override
            public String toString() {
                return name;
            }
        }

        @ParameterizedTest(name = "{index}: {0}")
        @MethodSource("provideValidMatrixMultiplicationTestCases")
        void shouldMultiply_whenMatrixAreCompatible(ValidMatrixMultiplicationTestCase testCase) {

            // given
            Matrix firstMatrix = Matrix.of2dArray(testCase.first());
            Matrix secondMatrix = Matrix.of2dArray(testCase.second());
            Matrix expectedMatrix = Matrix.of2dArray(testCase.expected());

            // when
            Matrix actualMatrix = firstMatrix.multiply(secondMatrix);

            // then
            assertEquals(expectedMatrix, actualMatrix);
        }

        static Stream<ValidMatrixMultiplicationTestCase> provideValidMatrixMultiplicationTestCases()
                throws Exception {

            ObjectMapper mapper = new ObjectMapper();
            try (InputStream is = MatrixMultiplicationTest.class
                    .getResourceAsStream("/tests/math/matrix/matrix-multiplication-valid.json")) {
                List<ValidMatrixMultiplicationTestCase> cases = mapper.readValue(is, new TypeReference<>() {});
                return cases.stream();
            }
        }
    }

    @Nested
    class InvalidCases {

        record InvalidMatrixMultiplicationTestCase(String name, BigDecimal[][] first, BigDecimal[][] second,
                                                   String expectedException, String expectedExceptionMessage) {
            @Override
            public String toString() {
                return name;
            }

            @SuppressWarnings("unchecked")
            public Class<? extends Exception> exceptionClass() {
                try {
                    return (Class<? extends Exception>) Class.forName(expectedException);
                } catch (ClassNotFoundException e) {
                    throw new RuntimeException(e);
                }
            }
        }

        @ParameterizedTest(name = "{index}: {0}")
        @MethodSource("provideInvalidMatrixMultiplicationTestCases")
        void shouldThrow_whenMatricesAreIncompatible(InvalidMatrixMultiplicationTestCase testCase) {

            // given
            Matrix firstMatrix = Matrix.of2dArray(testCase.first());
            Matrix secondMatrix = Matrix.of2dArray(testCase.second());

            // when
            Exception actualException = assertThrows(testCase.exceptionClass(), () -> firstMatrix.multiply(secondMatrix));

            // then
            assertEquals(testCase.expectedExceptionMessage, actualException.getMessage());
        }

        static Stream<InvalidMatrixMultiplicationTestCase> provideInvalidMatrixMultiplicationTestCases()
                throws Exception {

            ObjectMapper mapper = new ObjectMapper();
            try (InputStream is = MatrixMultiplicationTest.class
                    .getResourceAsStream("/tests/math/matrix/matrix-multiplication-invalid.json")) {
                List<InvalidMatrixMultiplicationTestCase> cases = mapper.readValue(is, new TypeReference<>() {});
                return cases.stream();
            }
        }
    }
}
