//
// Created by xuyifei on 25-5-9.
//

#ifndef BI_INDEX_LOGGER_H
#define BI_INDEX_LOGGER_H

#include <exception>
#include <sstream>
#include <iostream>

namespace biindex {
    using std::cerr;
    using std::cout;

    class FormattedException : public std::exception {
    private:
        std::string message;
    public:
        template<typename... Args>
        explicit FormattedException(Args &&... args) {
            std::ostringstream oss;
            (oss << ... << args); // C++17折叠表达式
            message = oss.str();
        }

        const char *what() const noexcept override {
            return message.c_str();
        }
    };
}

#endif //BI_INDEX_LOGGER_H
