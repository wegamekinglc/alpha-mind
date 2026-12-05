from sqlalchemy import BigInteger, Column, Double, String, TypeDecorator
from sqlalchemy.dialects.mysql import VARBINARY

from alphamind.data.intraday import SQL_CODE_LENGTH


class _SecurityCode(TypeDecorator):
    impl = (
        String(SQL_CODE_LENGTH)
        .with_variant(String(SQL_CODE_LENGTH, collation="C"), "postgresql")
        .with_variant(VARBINARY(4 * SQL_CODE_LENGTH), "mysql")
    )
    cache_ok = True

    def process_bind_param(self, value, dialect):
        if value is not None and dialect.name == "mysql":
            return value.encode("utf-8")
        return value

    def process_result_value(self, value, dialect):
        if value is not None and dialect.name == "mysql":
            return value.decode("utf-8")
        return value


class IntradayBarColumns:
    __tablename__ = "intraday_bar"
    __table_args__ = {"mysql_engine": "InnoDB"}

    bar_set_id = Column(BigInteger, primary_key=True, autoincrement=False)
    timestamp_ns = Column(BigInteger, primary_key=True, autoincrement=False)
    code = Column(_SecurityCode(), primary_key=True)
    open = Column(Double, nullable=False)
    close = Column(Double, nullable=False)


class IntradayTargetColumns:
    __tablename__ = "intraday_target"
    __table_args__ = {"mysql_engine": "InnoDB"}

    bar_set_id = Column(BigInteger, primary_key=True, autoincrement=False)
    strategy_id = Column(BigInteger, primary_key=True, autoincrement=False)
    timestamp_ns = Column(BigInteger, primary_key=True, autoincrement=False)
    code = Column(_SecurityCode(), primary_key=True)
    weight = Column(Double, nullable=False)
