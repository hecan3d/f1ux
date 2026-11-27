#pragma once

#include <algorithm>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace f1ux {

class DiagnosticEngine {
public:
    void register_source(const std::string& filename, const std::string& source) {
        std::vector<std::string> lines;
        std::istringstream iss(source);
        std::string line;
        while (std::getline(iss, line)) {
            if (!line.empty() && line.back() == '\r') {
                line.pop_back();
            }
            lines.push_back(std::move(line));
        }
        if (lines.empty()) {
            lines.emplace_back("");
        }
        sources_[filename] = std::move(lines);
    }

    std::string format(const std::string& code,
                       const std::string& filename,
                       int line,
                       int col,
                       int len,
                       const std::string& message) const {
        const int safe_line = std::max(1, line);
        const int safe_col  = std::max(1, col);
        const int safe_len  = std::max(1, len);

        std::ostringstream os;
        os << "Error[" << code << "] at "
           << (filename.empty() ? "<input>" : filename)
           << ":" << safe_line << ":" << safe_col << ": " << message;

        auto it = sources_.find(filename);
        if (it != sources_.end() && static_cast<size_t>(safe_line - 1) < it->second.size()) {
            const std::string& src_line = it->second[static_cast<size_t>(safe_line - 1)];
            const std::string ln_str = std::to_string(safe_line);
            const std::string pad(ln_str.size(), ' ');
            os << "\n " << ln_str << " | " << src_line
               << "\n " << pad << " | ";
            const int caret_offset = std::min(safe_col - 1, static_cast<int>(src_line.size()));
            for (int i = 0; i < caret_offset; ++i) {
                os << (src_line[static_cast<size_t>(i)] == '\t' ? '\t' : ' ');
            }
            for (int i = 0; i < safe_len; ++i) {
                os << '^';
            }
        }
        return os.str();
    }

private:
    std::unordered_map<std::string, std::vector<std::string>> sources_;
};

} // namespace f1ux
