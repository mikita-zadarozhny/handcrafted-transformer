package io.github.mikitazadarozhny.netz4j.math.vector;

import org.junit.jupiter.api.Nested;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import tools.jackson.core.type.TypeReference;
import tools.jackson.databind.ObjectMapper;

import java.io.InputStream;
import java.util.List;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

public class VectorAdditionTest {

    @Nested
    class ValidCases {

        record ValidVectorAdditionTestCase(String name, double[] first,
                                           double[] second, double[] expected) {
            @Override
            public String toString() {
                return name;
            }
        }

        @ParameterizedTest(name = "{index}: {0}")
        @MethodSource("provideValidVectorAdditionTestCases")
        void shouldAdd_whenVectorsAreCompatible(ValidVectorAdditionTestCase testCase) {

            // given
            Vector firstVector = Vector.of(testCase.first());
            Vector secondVector = Vector.of(testCase.second());
            Vector expectedVector = Vector.of(testCase.expected());

            // when
            Vector actualVector = firstVector.add(secondVector);

            // then
            assertEquals(expectedVector, actualVector);
        }

        static Stream<ValidVectorAdditionTestCase> provideValidVectorAdditionTestCases()
                throws Exception {

            ObjectMapper mapper = new ObjectMapper();
            try (InputStream is = ValidVectorAdditionTestCase.class
                    .getResourceAsStream("/tests/math/vector/vector-addition-valid.json")) {
                List<ValidVectorAdditionTestCase> cases = mapper.readValue(is, new TypeReference<>() {
                });
                return cases.stream();
            }
        }
    }

    @Nested
    class InvalidCases {

        record InvalidVectorAdditionTestCase(String name, double[] first, double[] second,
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
        @MethodSource("provideInvalidVectorAdditionTestCases")
        void shouldThrow_whenVectorsAreIncompatible(InvalidVectorAdditionTestCase testCase) {

            // given
            Vector firstVector = Vector.of(testCase.first());
            Vector secondVector = Vector.of(testCase.second());

            // when
            Exception actualException = assertThrows(testCase.exceptionClass(), () -> firstVector.add(secondVector));

            // then
            assertEquals(testCase.expectedExceptionMessage, actualException.getMessage());
        }

        static Stream<InvalidVectorAdditionTestCase> provideInvalidVectorAdditionTestCases()
                throws Exception {

            ObjectMapper mapper = new ObjectMapper();
            try (InputStream is = InvalidVectorAdditionTestCase.class
                    .getResourceAsStream("/tests/math/vector/vector-addition-invalid.json")) {
                List<InvalidVectorAdditionTestCase> cases = mapper.readValue(is, new TypeReference<>() {
                });
                return cases.stream();
            }
        }
    }
}
