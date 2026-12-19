# -*- coding: utf-8 -*-
"""
Created on 2017-8-23

@author: cheng.li
"""

import copy
import re
from dataclasses import replace

import calc_flow as cf
import pyarrow as pa
import pyarrow.compute as pc

from alphamind.data.arrow import as_arrow, drop_nulls, empty_table
from alphamind.formula.expressions import LAST, Expression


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


def _stage_cross_sections(expressions, table, group_name, membership, dependencies):
    # Each projection supports one grouping declaration. Nested kernels
    # need physical columns for cross-sectional inputs.
    staged = {}
    grouping = None

    def materialize(expr):
        name = f"__alpha_history_{len(staged)}"
        while name in table.column_names or name in dependencies:
            name = "_" + name
        staged[name] = expr
        return LAST(name)

    def stage(expr):
        nonlocal grouping
        if not isinstance(expr, Expression) or not expr.has_cross_section:
            return expr
        cross_section = expr.op.startswith("cs_")
        if cross_section:
            if grouping is not None and grouping != expr.args[-1]:
                return materialize(expr)
            grouping = expr.args[-1]
        args = []
        for arg in expr.args:
            if (
                (expr.is_time_series or cross_section)
                and isinstance(arg, Expression)
                and arg.has_cross_section
            ):
                args.append(materialize(arg))
            else:
                args.append(stage(arg))
        return replace(expr, args=tuple(args))

    expressions = [stage(expr) for expr in expressions]
    if staged:
        history = Transformer(staged).transform(group_name, table, membership=membership)
        for name in history.column_names:
            table = table.append_column(name, history[name])
    return expressions, table, grouping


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
    _membership = None

    def _with_membership(self, marker):
        # Preserve the two-argument transform hook on existing subclasses.
        scoped = copy.copy(self)
        scoped._membership = marker
        return scoped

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

    @property
    def has_cross_section(self):
        return any(
            isinstance(expr, Expression) and expr.has_cross_section for expr in self.expressions
        )

    @property
    def group_fields(self):
        return sorted(
            {
                field
                for expr in self.expressions
                if isinstance(expr, Expression)
                for field in expr.group_fields
            }
        )

    def transform(self, group_name, data, *, membership=None) -> pa.Table:
        table = as_arrow(data)
        if membership is None:
            membership = self._membership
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
            required = {group_name, "trade_date"}.union(self.group_fields)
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
            expressions, table, grouping = _stage_cross_sections(
                self.expressions, table, group_name, membership, self.dependency
            )
            if grouping:
                # Grouped results arrive in partition order. Restore the input
                # order before attaching keys or combining with other outputs.
                row_id = "__alpha_row_id"
                reserved = set(table.column_names).union(self.dependency)
                while row_id in reserved:
                    row_id = "_" + row_id
                table = table.append_column(row_id, pc.cumulative_sum(pa.repeat(1, table.num_rows)))
            source = cf.table_input(
                "input",
                schema=table.schema,
                entity_by=(group_name,),
                event_time="trade_date",
                sequence_by=("trade_date",),
            )
        else:
            source = None
            expressions = self.expressions

        temporary_names = [f"__alpha_factor_{index}" for index in range(len(self.names))]
        if set(temporary_names).intersection(table.column_names):
            raise ValueError("Input contains reserved factor column names")

        simple_shifts = []
        remaining = []
        sql_compatible = all(
            re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) for name in table.column_names
        )
        for temporary, expression in zip(temporary_names, expressions):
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
                        expression.bind(input_table, membership=membership)
                        if isinstance(expression, Expression)
                        else input_table[expression]
                    )
                return input_table.with_columns(features).select(*projection)

            if source is None:
                result = cf.compute(table, build)
            else:
                result = build(source).collect(table)
            if row_id is not None:
                result = result.sort_by(row_id)
            result_columns.update({name: result[name] for name in temporary})

        if simple_shifts:
            shifted = _compute_simple_shifts(table, group_name, simple_shifts)
            result_columns.update({name: shifted[name] for name, _ in simple_shifts})

        return pa.Table.from_arrays(
            [result_columns[name] for name in temporary_names], names=self.names
        )
