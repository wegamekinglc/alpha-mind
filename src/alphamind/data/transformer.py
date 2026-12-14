# -*- coding: utf-8 -*-
"""
Created on 2017-8-23

@author: cheng.li
"""

import re

import calc_flow as cf
import pyarrow as pa

from alphamind.data.arrow import as_arrow, drop_nulls, empty_table
from alphamind.formula.expressions import Expression


def _quote_identifier(name):
    return '"' + name.replace('"', '""') + '"'


def _is_simple_shift(expression):
    return (
        isinstance(expression, Expression)
        and expression.op == "shift"
        and expression.args[0].op == "column"
    )


def _compute_simple_shifts(table, group_name, expressions):
    projections = []
    for temporary, expression in expressions:
        column = expression.args[0].args[0]
        periods = expression.args[1]
        projections.append(
            f"LAG({_quote_identifier(column)}, {periods}) OVER ("
            f"PARTITION BY {_quote_identifier(group_name)} "
            f'ORDER BY "trade_date") AS {_quote_identifier(temporary)}'
        )
    query = (
        "SELECT "
        + ", ".join(projections)
        + f' FROM input ORDER BY "trade_date", {_quote_identifier(group_name)}'
    )
    return cf.compute(table, lambda input_table: input_table.sql(query))


def factor_translator(factor_pool):
    if not factor_pool:
        return None, None
    if isinstance(factor_pool, str):
        return {factor_pool: factor_pool}, [factor_pool]
    if isinstance(factor_pool, Expression):
        return {str(factor_pool): factor_pool}, factor_pool.fields
    if isinstance(factor_pool, dict):
        dependency = set()
        for name, expression in factor_pool.items():
            if not isinstance(name, str):
                raise ValueError(f"factor_name {name} should be string")
            if not isinstance(expression, (Expression, str)):
                raise ValueError(f"expression {name} should be an Expression or a string")
            dependency.update(
                expression.fields if isinstance(expression, Expression) else [expression]
            )
        return dict(factor_pool), sorted(dependency)
    if isinstance(factor_pool, (list, tuple)):
        expressions = {}
        dependency = set()
        for factor in factor_pool:
            if isinstance(factor, str):
                expressions[factor] = factor
                dependency.add(factor)
            elif isinstance(factor, Expression):
                expressions[str(factor)] = factor
                dependency.update(factor.fields)
            else:
                raise ValueError(f"Invalid factor: {factor}")
        return expressions, sorted(dependency)
    raise ValueError(f"{factor_pool} is not in valid format as factors")


class Transformer:
    def __init__(self, expressions):
        expression_dict, expression_dependency = factor_translator(expressions)
        if expression_dict:
            self.names = sorted(expression_dict)
            self.expressions = [expression_dict[name] for name in self.names]
            self.dependency = expression_dependency
        else:
            self.names = []
            self.expressions = []
            self.dependency = []

    def _group_fields(self):
        return {
            name
            for expression in self.expressions
            if isinstance(expression, Expression)
            for name in expression.group_fields
        }

    def transform(self, group_name, data) -> pa.Table:
        table = as_arrow(data)
        if not self.names or table.num_rows == 0:
            return empty_table(self.names)
        requires_order = any(
            isinstance(expression, Expression) and expression.requires_order
            for expression in self.expressions
        )
        row_id = None
        if requires_order:
            if "trade_date" not in table.column_names:
                raise ValueError("Ordered factor expressions require a trade_date column")
            if group_name not in table.column_names:
                raise ValueError(f"Ordered factor expressions require a {group_name} column")
            grouping_names = self._group_fields()
            required = {group_name, "trade_date"}.union(grouping_names)
            table = drop_nulls(table, sorted(required), drop_nan=False)
            schema = pa.schema(
                [
                    pa.field(
                        field.name,
                        field.type,
                        nullable=False if field.name in required else field.nullable,
                        metadata=field.metadata,
                    )
                    for field in table.schema
                ]
            )
            table = pa.Table.from_arrays(table.columns, schema=schema)
            table = table.sort_by([("trade_date", "ascending"), (group_name, "ascending")])
            inputs = table
            if grouping_names:
                # Calc Flow can emit cross-sections in partition order instead of entity order.
                row_id = "__alpha_row_id"
                reserved = set(table.column_names).union(self.dependency)
                while row_id in reserved:
                    row_id = "_" + row_id
                inputs = table.append_column(row_id, pa.array(range(table.num_rows), pa.int64()))
            source = cf.table_input(
                "input",
                schema=inputs.schema,
                entity_by=(group_name,),
                event_time="trade_date",
                sequence_by=("trade_date",),
            )
        else:
            source = None

        temporary_names = [f"__alpha_factor_{index}" for index in range(len(self.names))]
        if set(temporary_names).intersection(table.column_names):
            raise ValueError("Input contains reserved factor column names")

        simple_shifts = []
        remaining = []
        sql_compatible = all(
            re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) for name in table.column_names
        )
        for temporary, expression in zip(temporary_names, self.expressions):
            if sql_compatible and _is_simple_shift(expression):
                simple_shifts.append((temporary, expression))
            else:
                remaining.append((temporary, expression))

        result_columns = {}
        if remaining:
            temporary = [name for name, _ in remaining]
            projection = temporary if row_id is None else [*temporary, row_id]

            def build(input_table):
                features = {}
                for name, expression in remaining:
                    features[name] = (
                        expression.bind(input_table)
                        if isinstance(expression, Expression)
                        else input_table[expression]
                    )
                return input_table.with_columns(features).select(*projection)

            if source is None:
                result = cf.compute(table, build)
            else:
                result = build(source).collect(inputs)
                if row_id is not None:
                    result = result.sort_by([(row_id, "ascending")])
            result_columns.update({name: result[name] for name in temporary})

        if simple_shifts:
            shifted = _compute_simple_shifts(table, group_name, simple_shifts)
            result_columns.update({name: shifted[name] for name, _ in simple_shifts})

        return pa.Table.from_arrays(
            [result_columns[name] for name in temporary_names], names=self.names
        )
