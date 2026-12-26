// 中文：只有列号有序的行才可二分查找，其余按登记顺序定位，缺列不插入新槽。
// English: Use binary search only for ordered columns. Otherwise scan in registration order without inserting missing slots.
namespace {
using SparseRow = std::vector<std::pair<sunindextype, double>>;

bool orderedColumns(const SparseRow &row) {
  return std::is_sorted(row.begin(), row.end(),
      [](const auto &a, const auto &b) { return a.first < b.first; });
}

SparseRow::iterator findColumn(SparseRow &row, sunindextype column, bool sorted) {
  if (!sorted)
    return std::find_if(row.begin(), row.end(),
        [column](const auto &entry) { return entry.first == column; });
  auto pos = std::lower_bound(row.begin(), row.end(), column,
      [](const auto &entry, sunindextype index) { return entry.first < index; });
  return pos != row.end() && pos->first == column ? pos : row.end();
}
} // namespace
