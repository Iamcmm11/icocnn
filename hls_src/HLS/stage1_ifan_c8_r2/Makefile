CXX ?= g++
CXXFLAGS ?= -std=c++11 -O2 -I. -Ifull_stage1_legacy -Ifrontend_dual_feature -Ifeature_maba -Ipost_maba -Itemporal_r1 -Wall -Wextra -Wno-unknown-pragmas

TARGET = test_ifan_dual_frontend
FULL_TARGET = test_ifan_stage1
MABA_TARGET = test_feature_maba
POST_TARGET = test_post_maba
TEMPORAL_TARGET = test_ifan_temporal_r1
POOL_TARGET = test_ifan_pool_r2_r1
R1_TARGET = test_ifan_r1_block
SRCS = frontend_dual_feature/ifan_dual_frontend.cpp full_stage1_legacy/ifan_stage1_engines.cpp frontend_dual_feature/test_ifan_dual_frontend.cpp
FULL_SRCS = full_stage1_legacy/ifan_stage1.cpp full_stage1_legacy/ifan_stage1_engines.cpp full_stage1_legacy/test_ifan_stage1.cpp
MABA_SRCS = feature_maba/ifan_stage1_maba.cpp feature_maba/test_feature_maba.cpp
POST_SRCS = post_maba/ifan_stage1_post.cpp post_maba/test_post_maba.cpp
TEMPORAL_SRCS = temporal_r1/ifan_temporal_r1.cpp temporal_r1/test_ifan_temporal_r1.cpp
POOL_SRCS = pool_r2_r1/ifan_pool_r2_r1.cpp full_stage1_legacy/ifan_stage1_engines.cpp pool_r2_r1/test_ifan_pool_r2_r1.cpp
R1_SRCS = r1_block/ifan_r1_block.cpp full_stage1_legacy/ifan_stage1_engines.cpp r1_block/test_ifan_r1_block.cpp

.PHONY: all clean run full run-full maba run-maba post run-post temporal run-temporal pool run-pool r1 run-r1

all: $(TARGET)

$(TARGET): $(SRCS) frontend_dual_feature/ifan_dual_frontend.hpp full_stage1_legacy/ifan_stage1.hpp full_stage1_legacy/ifan_stage1_engines.hpp
	$(CXX) $(CXXFLAGS) $(SRCS) -o $(TARGET)

full: $(FULL_TARGET)

$(FULL_TARGET): $(FULL_SRCS) full_stage1_legacy/ifan_stage1.hpp full_stage1_legacy/ifan_stage1_engines.hpp
	$(CXX) $(CXXFLAGS) $(FULL_SRCS) -o $(FULL_TARGET)

maba: $(MABA_TARGET)

$(MABA_TARGET): $(MABA_SRCS) full_stage1_legacy/ifan_stage1.hpp feature_maba/ifan_stage1_maba.hpp
	$(CXX) $(CXXFLAGS) $(MABA_SRCS) -o $(MABA_TARGET)

post: $(POST_TARGET)

$(POST_TARGET): $(POST_SRCS) full_stage1_legacy/ifan_stage1.hpp feature_maba/ifan_stage1_maba.hpp post_maba/ifan_stage1_post.hpp
	$(CXX) $(CXXFLAGS) $(POST_SRCS) -o $(POST_TARGET)

run: $(TARGET)
	./$(TARGET)

run-full: $(FULL_TARGET)
	./$(FULL_TARGET)

run-maba: $(MABA_TARGET)
	./$(MABA_TARGET)

run-post: $(POST_TARGET)
	./$(POST_TARGET)

temporal: $(TEMPORAL_TARGET)

$(TEMPORAL_TARGET): $(TEMPORAL_SRCS) full_stage1_legacy/ifan_stage1.hpp temporal_r1/ifan_temporal_r1.hpp
	$(CXX) $(CXXFLAGS) $(TEMPORAL_SRCS) -o $(TEMPORAL_TARGET)

run-temporal: $(TEMPORAL_TARGET)
	./$(TEMPORAL_TARGET)

pool: $(POOL_TARGET)

$(POOL_TARGET): $(POOL_SRCS) pool_r2_r1/ifan_pool_r2_r1.hpp full_stage1_legacy/ifan_stage1_engines.hpp
	$(CXX) $(CXXFLAGS) $(POOL_SRCS) -o $(POOL_TARGET)

run-pool: $(POOL_TARGET)
	./$(POOL_TARGET)

r1: $(R1_TARGET)

$(R1_TARGET): $(R1_SRCS) r1_block/ifan_r1_block.hpp full_stage1_legacy/ifan_stage1_engines.hpp
	$(CXX) $(CXXFLAGS) $(R1_SRCS) -o $(R1_TARGET)

run-r1: $(R1_TARGET)
	./$(R1_TARGET)

clean:
	rm -f $(TARGET) $(TARGET).exe $(FULL_TARGET) $(FULL_TARGET).exe $(MABA_TARGET) $(MABA_TARGET).exe $(POST_TARGET) $(POST_TARGET).exe $(TEMPORAL_TARGET) $(TEMPORAL_TARGET).exe $(POOL_TARGET) $(POOL_TARGET).exe $(R1_TARGET) $(R1_TARGET).exe
