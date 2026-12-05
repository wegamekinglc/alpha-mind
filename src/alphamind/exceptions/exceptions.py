# -*- coding: utf-8 -*-
"""
Created on 2018-6-12

@author: cheng.li
"""


class PortfolioBuilderException(Exception):
    def __init__(
        self, msg, *, status=None, trade_date=None, initial_status=None, solver_status=None
    ):
        super().__init__(msg)
        self.msg = msg
        self.status = status
        self.trade_date = trade_date
        self.initial_status = initial_status
        self.solver_status = solver_status

    def __str__(self):
        return str(self.msg)
