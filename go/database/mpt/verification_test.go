// Copyright (c) 2025 Sonic Operations Ltd
//
// Use of this software is governed by the Business Source License included
// in the LICENSE file and at soniclabs.com/bsl11.
//
// Change Date: 2028-4-16
//
// On the date above, in accordance with the Business Source License, use of
// this software will be governed by the GNU Lesser General Public License v3.

package mpt

import (
	"context"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"syscall"
	"testing"

	"github.com/0xsoniclabs/carmen/go/backend/stock"
	"github.com/0xsoniclabs/carmen/go/backend/stock/file"
	"github.com/0xsoniclabs/carmen/go/backend/utils"
	"github.com/0xsoniclabs/carmen/go/common"
	"github.com/0xsoniclabs/carmen/go/common/amount"
	"github.com/0xsoniclabs/carmen/go/common/interrupt"
	"github.com/0xsoniclabs/carmen/go/common/iter_utils"
	"github.com/0xsoniclabs/carmen/go/common/result"
	"github.com/stretchr/testify/require"
	"go.uber.org/mock/gomock"
)

// rootsFromSlice adapts a slice of roots to the iterator type expected by
// the verification API.
func rootsFromSlice(roots []Root) iter_utils.ResultSeq2[uint64, Root] {
	return iter_utils.OkSeq2(iter_utils.Enumerate(roots))
}

const N = 100

var forestFiles = []string{
	"",
	"accounts",
	"accounts/freelist.dat",
	"accounts/meta.json",
	"accounts/values.dat",
	"branches",
	"branches/freelist.dat",
	"branches/meta.json",
	"branches/values.dat",
	"extensions",
	"extensions/freelist.dat",
	"extensions/meta.json",
	"extensions/values.dat",
	"values",
	"values/freelist.dat",
	"values/meta.json",
	"values/values.dat",
}

func TestVerification_VerifyValidForest(t *testing.T) {
	runVerificationTest(t, func(t *testing.T, dir string, config MptConfig, roots []Root) {
		if err := verifyFileForest(context.Background(), dir, config, rootsFromSlice(roots), NilVerificationObserver{}); err != nil {
			t.Errorf("found unexpected error in fresh forest: %v", err)
		}
	})
}

func TestVerification_ArchiveWithoutDeltaStockIsValid(t *testing.T) {
	require := require.New(t)
	dir := t.TempDir()
	createArchiveWithoutDeltaStock(t, dir)

	require.NoError(VerifyArchiveTrie(context.Background(), dir, S5ArchiveConfig, NilVerificationObserver{}))
}

func TestVerification_ArchiveWithoutDeltaStockAndCheckpointIsValid(t *testing.T) {
	require := require.New(t)
	dir := t.TempDir()
	archive, err := OpenArchiveTrie(dir, S5ArchiveConfig, NodeCacheConfig{Capacity: 1000}, ArchiveConfig{})
	require.NoError(err)
	require.NoError(archive.Add(0, common.Update{
		Balances: []common.BalanceUpdate{{Account: common.Address{1}, Balance: amount.New(1)}},
	}, nil))
	require.NoError(archive.Close())
	require.NoFileExists(filepath.Join(dir, "checkpoint", "committed"))
	require.NoError(os.RemoveAll(filepath.Join(dir, "branch_deltas")))
	require.NoError(utils.WriteJsonFile(filepath.Join(dir, "forest.json"), ForestMetadata{Configuration: S5ArchiveConfig.Name}))

	require.NoError(VerifyArchiveTrie(context.Background(), dir, S5ArchiveConfig, NilVerificationObserver{}))
}

func TestVerification_LiveTrieWithoutDeltaStockIsValid(t *testing.T) {
	require := require.New(t)
	dir := t.TempDir()
	state, err := OpenGoFileState(dir, S5LiveConfig, NodeCacheConfig{Capacity: 1000})
	require.NoError(err)
	require.NoError(state.SetNonce(common.Address{1}, common.ToNonce(1)))
	require.NoError(state.Close())
	require.NoError(os.RemoveAll(filepath.Join(dir, "branch_deltas")))

	require.NoError(VerifyFileLiveTrie(context.Background(), dir, S5LiveConfig, NilVerificationObserver{}))
}

func TestVerification_openVerificationNodeSource_ReportsADeltaStockThatCanNotBeChecked(t *testing.T) {
	runVerificationTest(t, func(t *testing.T, dir string, config MptConfig, _ []Root) {
		require := require.New(t)
		// A link to itself can not be followed, which differs from a missing stock.
		deltasDir := filepath.Join(dir, "branch_deltas")
		require.NoError(os.RemoveAll(deltasDir))
		require.NoError(os.Symlink(deltasDir, deltasDir))

		_, err := openVerificationNodeSource(t.Context(), dir, config)
		require.ErrorIs(err, syscall.ELOOP)
	})
}

func TestVerification_verifyForest_ReportsADeltaStockThatCanNotBeChecked(t *testing.T) {
	runVerificationTest(t, func(t *testing.T, dir string, config MptConfig, roots []Root) {
		require := require.New(t)
		deltasDir := filepath.Join(dir, "branch_deltas")
		require.NoError(os.RemoveAll(deltasDir))
		source, err := openVerificationNodeSource(t.Context(), dir, config)
		require.NoError(err)
		defer func() { require.NoError(source.Close()) }()
		// A link to itself can not be followed, which differs from a missing stock.
		require.NoError(os.Symlink(deltasDir, deltasDir))

		err = verifyForest(dir, config, rootsFromSlice(roots), source, NilVerificationObserver{})
		require.ErrorIs(err, syscall.ELOOP)
	})
}

func TestVerification_VerificationObserverIsKeptUpdatedOnEvents(t *testing.T) {
	runVerificationTest(t, func(t *testing.T, dir string, config MptConfig, roots []Root) {

		ctrl := gomock.NewController(t)
		observer := NewMockVerificationObserver(ctrl)

		gomock.InOrder(
			observer.EXPECT().StartVerification(),
			observer.EXPECT().Progress(gomock.Any()).MinTimes(1),
			observer.EXPECT().EndVerification(nil),
		)

		if err := verifyFileForest(context.Background(), dir, config, rootsFromSlice(roots), observer); err != nil {
			t.Errorf("found unexpected error in fresh forest: %v", err)
		}
	})
}

func TestVerification_RootIteratorFailureIsDetected(t *testing.T) {
	runVerificationTest(t, func(t *testing.T, dir string, config MptConfig, roots []Root) {
		require := require.New(t)

		injected := errors.New("injected failure")
		failing := func(yield func(result.Result[iter_utils.Pair[uint64, Root]]) bool) {
			if !yield(result.Ok(iter_utils.Pair[uint64, Root]{Key: 0, Value: roots[0]})) {
				return
			}
			yield(result.Err[iter_utils.Pair[uint64, Root]](injected))
		}

		err := verifyFileForest(context.Background(), dir, config, failing, NilVerificationObserver{})
		require.ErrorIs(err, injected)
	})
}

func TestVerification_MissingFileIsDetected(t *testing.T) {
	t.Parallel()
	for _, file := range forestFiles {
		t.Run(file, func(t *testing.T) {
			runVerificationTest(t, func(t *testing.T, dir string, config MptConfig, roots []Root) {
				if err := os.RemoveAll(dir + "/" + file); err != nil {
					t.Fatalf("failed to delete file %v: %v", file, err)
				}
				if err := verifyFileForest(context.Background(), dir, config, rootsFromSlice(roots), NilVerificationObserver{}); err == nil {
					t.Errorf("The missing file %v should have been detected", file)
				}
			})
		})
	}
}

func TestVerification_ModifiedFileIsDetected(t *testing.T) {
	t.Parallel()
	for _, file := range forestFiles {
		t.Run(file, func(t *testing.T) {
			runVerificationTest(t, func(t *testing.T, dir string, config MptConfig, roots []Root) {
				path := dir + "/" + file
				if isDirectory(path) {
					return
				}

				data, err := os.ReadFile(path)
				if err != nil {
					t.Fatalf("failed to read file %v: %v", path, err)
				}
				if len(data) == 0 {
					return
				}
				// Modify the content of the file a lot since some files contain
				// unused data that is not covered by the validation. Finer-grained
				// changes are checked below.
				for i := range data {
					data[i]++
				}
				if err := os.WriteFile(path, data, 0600); err != nil {
					t.Fatalf("failed to write modified file content: %v", err)
				}

				if err := verifyFileForest(context.Background(), dir, config, rootsFromSlice(roots), NilVerificationObserver{}); err == nil {
					t.Errorf("Modified file %v should have been detected", file)
				}
			})
		})
	}
}

func TestVerification_ModifiedRootIsDetected(t *testing.T) {
	runVerificationTest(t, func(t *testing.T, dir string, config MptConfig, roots []Root) {
		_, encoder, _, _, _ := config.GetEncoders()

		root := NewNodeReference(EmptyId())
		for i := range roots {
			if roots[i].NodeRef.Id().IsBranch() {
				root = roots[i].NodeRef
				break
			}
		}
		if !root.Id().IsBranch() {
			t.Fatalf("no root referencing a branch found")
		}

		stock, err := file.OpenStock[uint64](encoder, dir+"/branches")
		if err != nil {
			t.Fatalf("failed to open stock")
		}

		node, err := stock.Get(root.Id().Index())
		if err != nil {
			t.Fatalf("failed to load node from stock: %v", err)
		}

		a := 0
		b := 1
		for node.children[b].Id().IsEmpty() {
			b++
		}
		node.children[a], node.children[b] = node.children[b], node.children[a]
		node.hashes[a], node.hashes[b] = node.hashes[b], node.hashes[a]

		if err := stock.Set(root.Id().Index(), node); err != nil {
			t.Fatalf("failed to update node: %v", err)
		}

		if err := stock.Close(); err != nil {
			t.Fatalf("failed to close stock: %v", err)
		}

		if err := verifyFileForest(context.Background(), dir, config, rootsFromSlice(roots), NilVerificationObserver{}); err == nil {
			t.Errorf("Modified root node should have been detected")
		}
	})
}

func TestVerification_AccountBalanceModificationIsDetected(t *testing.T) {
	runVerificationTest(t, func(t *testing.T, dir string, config MptConfig, roots []Root) {
		encoder, _, _, _, _ := config.GetEncoders()

		modifyNode(t, dir+"/accounts", encoder, func(node *AccountNode) {
			node.info.Balance = amount.Add(node.info.Balance, amount.New(1))
		})

		if err := verifyFileForest(context.Background(), dir, config, rootsFromSlice(roots), NilVerificationObserver{}); err == nil {
			t.Errorf("Modified node should have been detected")
		}
	})
}

func TestVerification_AccountNonceModificationIsDetected(t *testing.T) {
	runVerificationTest(t, func(t *testing.T, dir string, config MptConfig, roots []Root) {
		encoder, _, _, _, _ := config.GetEncoders()

		modifyNode(t, dir+"/accounts", encoder, func(node *AccountNode) {
			node.info.Nonce[2]++
		})

		if err := verifyFileForest(context.Background(), dir, config, rootsFromSlice(roots), NilVerificationObserver{}); err == nil {
			t.Errorf("Modified node should have been detected")
		}
	})
}

func TestVerification_AccountCodeHashModificationIsDetected(t *testing.T) {
	runVerificationTest(t, func(t *testing.T, dir string, config MptConfig, roots []Root) {
		encoder, _, _, _, _ := config.GetEncoders()

		modifyNode(t, dir+"/accounts", encoder, func(node *AccountNode) {
			node.info.CodeHash[2]++
		})

		if err := verifyFileForest(context.Background(), dir, config, rootsFromSlice(roots), NilVerificationObserver{}); err == nil {
			t.Errorf("Modified node should have been detected")
		}
	})
}

func TestVerification_AccountStorageModificationIsDetected(t *testing.T) {
	runVerificationTest(t, func(t *testing.T, dir string, config MptConfig, roots []Root) {
		encoder, _, _, _, _ := config.GetEncoders()

		modifyNode(t, dir+"/accounts", encoder, func(node *AccountNode) {
			node.storage = NewNodeReference(ValueId(123456789)) // invalid in test forest
		})

		if err := verifyFileForest(context.Background(), dir, config, rootsFromSlice(roots), NilVerificationObserver{}); err == nil {
			t.Errorf("Modified node should have been detected")
		}
	})
}

func TestVerification_AccountNodeHashModificationIsDetected(t *testing.T) {
	runVerificationTest(t, func(t *testing.T, dir string, config MptConfig, roots []Root) {
		if config.HashStorageLocation != HashStoredWithNode {
			return
		}
		encoder, _, _, _, _ := config.GetEncoders()

		modifyNode(t, dir+"/accounts", encoder, func(node *AccountNode) {
			node.hash[3]++
		})

		if err := verifyFileForest(context.Background(), dir, config, rootsFromSlice(roots), NilVerificationObserver{}); err == nil {
			t.Errorf("Modified node should have been detected")
		}
	})
}

func TestVerification_AccountStorageHashModificationIsDetected(t *testing.T) {
	runVerificationTest(t, func(t *testing.T, dir string, config MptConfig, roots []Root) {
		if config.HashStorageLocation != HashStoredWithParent {
			return
		}
		encoder, _, _, _, _ := config.GetEncoders()

		modifyNode(t, dir+"/accounts", encoder, func(node *AccountNode) {
			node.storageHash[3]++
		})

		if err := verifyFileForest(context.Background(), dir, config, rootsFromSlice(roots), NilVerificationObserver{}); err == nil {
			t.Errorf("Modified node should have been detected")
		}
	})
}

func TestVerification_BranchChildIdModificationIsDetected(t *testing.T) {
	runVerificationTest(t, func(t *testing.T, dir string, config MptConfig, roots []Root) {
		_, encoder, _, _, _ := config.GetEncoders()

		modifyNode(t, dir+"/branches", encoder, func(node *BranchNode) {
			node.children[8] = NewNodeReference(ValueId(123456789)) // does not exist in test forest
		})

		if err := verifyFileForest(context.Background(), dir, config, rootsFromSlice(roots), NilVerificationObserver{}); err == nil {
			t.Errorf("Modified node should have been detected")
		}
	})
}

func TestVerificationNodeSource_getReadAccess_FailsForADeltaBranchWithoutDeltaStock(t *testing.T) {
	require := require.New(t)
	dir := t.TempDir()
	createArchiveWithoutDeltaStock(t, dir)
	source, err := openVerificationNodeSource(t.Context(), dir, S5ArchiveConfig)
	require.NoError(err)
	defer func() { require.NoError(source.Close()) }()

	ref := NewNodeReference(DeltaBranchId(0))
	_, err = source.getReadAccess(&ref)
	require.ErrorContains(err, "delta branch node 0 is not present")
	require.NoDirExists(filepath.Join(dir, "branch_deltas"))
}

func TestVerification_BranchNodeHashModificationIsDetected(t *testing.T) {
	runVerificationTest(t, func(t *testing.T, dir string, config MptConfig, roots []Root) {
		if config.HashStorageLocation != HashStoredWithNode {
			return
		}
		_, encoder, _, _, _ := config.GetEncoders()

		modifyNode(t, dir+"/branches", encoder, func(node *BranchNode) {
			node.hash[4]++
		})

		if err := verifyFileForest(context.Background(), dir, config, rootsFromSlice(roots), NilVerificationObserver{}); err == nil {
			t.Errorf("Modified node should have been detected")
		}
	})
}

func TestVerification_BranchChildHashModificationIsDetected(t *testing.T) {
	runVerificationTest(t, func(t *testing.T, dir string, config MptConfig, roots []Root) {
		if config.HashStorageLocation != HashStoredWithParent {
			return
		}
		_, encoder, _, _, _ := config.GetEncoders()

		modifyNode(t, dir+"/branches", encoder, func(node *BranchNode) {
			for i := range node.children {
				child := &node.children[i]
				if !child.Id().IsEmpty() {
					node.hashes[i][4]++
					break
				}
			}
		})

		if err := verifyFileForest(context.Background(), dir, config, rootsFromSlice(roots), NilVerificationObserver{}); err == nil {
			t.Errorf("Modified node should have been detected")
		}
	})
}

func TestVerification_BranchDeltaNodeHashModificationIsDetected(t *testing.T) {
	runVerificationTest(t, func(t *testing.T, dir string, config MptConfig, roots []Root) {
		if config.HashStorageLocation != HashStoredWithNode {
			return
		}
		require := require.New(t)
		_, _, encoder, _, _ := config.GetEncoders()

		modifyNode(t, dir+"/branch_deltas", encoder, func(node *BranchNode) {
			node.hash[4]++
		})

		require.Error(verifyFileForest(context.Background(), dir, config, rootsFromSlice(roots), NilVerificationObserver{}))
	})
}

func TestVerification_BranchDeltaChildHashModificationIsDetected(t *testing.T) {
	runVerificationTest(t, func(t *testing.T, dir string, config MptConfig, roots []Root) {
		if config.HashStorageLocation != HashStoredWithParent {
			return
		}
		require := require.New(t)
		_, _, encoder, _, _ := config.GetEncoders()

		modifyNode(t, dir+"/branch_deltas", encoder, func(node *BranchNode) {
			for i := range node.children {
				if node.deltaMask&(1<<i) != 0 {
					node.hashes[i][4]++
					break
				}
			}
		})

		require.Error(verifyFileForest(context.Background(), dir, config, rootsFromSlice(roots), NilVerificationObserver{}))
	})
}

func TestVerification_BranchDeltaWithInvalidBaseIsDetected(t *testing.T) {
	tests := map[string]func(base NodeId) NodeId{
		"empty":     func(NodeId) NodeId { return EmptyId() },
		"account":   func(base NodeId) NodeId { return AccountId(base.Index()) },
		"extension": func(base NodeId) NodeId { return ExtensionId(base.Index()) },
		"value":     func(base NodeId) NodeId { return ValueId(base.Index()) },
		"delta":     func(base NodeId) NodeId { return DeltaBranchId(base.Index()) },
	}
	for name, change := range tests {
		t.Run(name, func(t *testing.T) {
			runVerificationTest(t, func(t *testing.T, dir string, config MptConfig, roots []Root) {
				require := require.New(t)
				_, _, encoder, _, _ := config.GetEncoders()

				modifyNode(t, dir+"/branch_deltas", encoder, func(node *BranchNode) {
					node.base = change(node.base)
				})

				err := verifyFileForest(context.Background(), dir, config, rootsFromSlice(roots), NilVerificationObserver{})
				require.ErrorContains(err, "is not a full branch node")
			})
		})
	}
}

func TestVerification_BranchDeltaWithMissingBaseIsDetected(t *testing.T) {
	runVerificationTest(t, func(t *testing.T, dir string, config MptConfig, roots []Root) {
		require := require.New(t)
		_, _, encoder, _, _ := config.GetEncoders()

		modifyNode(t, dir+"/branch_deltas", encoder, func(node *BranchNode) {
			node.base = BranchId(1 << 30)
		})

		err := verifyFileForest(context.Background(), dir, config, rootsFromSlice(roots), NilVerificationObserver{})
		require.ErrorContains(err, "contains invalid reference to node B-1073741824")
	})
}

func TestVerification_ExtensionPathModificationIsDetected(t *testing.T) {
	runVerificationTest(t, func(t *testing.T, dir string, config MptConfig, roots []Root) {
		_, _, _, encoder, _ := config.GetEncoders()

		modifyNode(t, dir+"/extensions", encoder, func(node *ExtensionNode) {
			node.path.path[0] = ^node.path.path[0]
		})

		if err := verifyFileForest(context.Background(), dir, config, rootsFromSlice(roots), NilVerificationObserver{}); err == nil {
			t.Errorf("Modified node should have been detected")
		}
	})
}

func TestVerification_ExtensionNextModificationIsDetected(t *testing.T) {
	runVerificationTest(t, func(t *testing.T, dir string, config MptConfig, roots []Root) {
		_, _, _, encoder, _ := config.GetEncoders()

		modifyNode(t, dir+"/extensions", encoder, func(node *ExtensionNode) {
			node.next = NewNodeReference(BranchId(123456789))
		})

		if err := verifyFileForest(context.Background(), dir, config, rootsFromSlice(roots), NilVerificationObserver{}); err == nil {
			t.Errorf("Modified node should have been detected")
		}
	})
}

func TestVerification_ExtensionNodeHashModificationIsDetected(t *testing.T) {
	runVerificationTest(t, func(t *testing.T, dir string, config MptConfig, roots []Root) {
		if config.HashStorageLocation != HashStoredWithNode {
			return
		}
		_, _, _, encoder, _ := config.GetEncoders()

		modifyNode(t, dir+"/extensions", encoder, func(node *ExtensionNode) {
			node.hash[24]++
		})

		if err := verifyFileForest(context.Background(), dir, config, rootsFromSlice(roots), NilVerificationObserver{}); err == nil {
			t.Errorf("Modified node should have been detected")
		}
	})
}

func TestVerification_ExtensionNextHashModificationIsDetected(t *testing.T) {
	runVerificationTest(t, func(t *testing.T, dir string, config MptConfig, roots []Root) {
		if config.HashStorageLocation != HashStoredWithParent {
			return
		}
		_, _, _, encoder, _ := config.GetEncoders()

		modifyNode(t, dir+"/extensions", encoder, func(node *ExtensionNode) {
			node.nextHash[24]++
		})

		if err := verifyFileForest(context.Background(), dir, config, rootsFromSlice(roots), NilVerificationObserver{}); err == nil {
			t.Errorf("Modified node should have been detected")
		}
	})
}

func TestVerification_ValueKeyModificationIsDetected(t *testing.T) {
	runVerificationTest(t, func(t *testing.T, dir string, config MptConfig, roots []Root) {
		_, _, _, _, encoder := config.GetEncoders()

		modifyNode(t, dir+"/values", encoder, func(node *ValueNode) {
			node.key[5]++
		})

		if err := verifyFileForest(context.Background(), dir, config, rootsFromSlice(roots), NilVerificationObserver{}); err == nil {
			t.Errorf("Modified node should have been detected")
		}
	})
}

func TestVerification_ValueModificationIsDetected(t *testing.T) {
	runVerificationTest(t, func(t *testing.T, dir string, config MptConfig, roots []Root) {
		_, _, _, _, encoder := config.GetEncoders()

		modifyNode(t, dir+"/values", encoder, func(node *ValueNode) {
			node.value[12]++
		})

		if err := verifyFileForest(context.Background(), dir, config, rootsFromSlice(roots), NilVerificationObserver{}); err == nil {
			t.Errorf("Modified node should have been detected")
		}
	})
}

func TestVerification_ValueNodeHashModificationIsDetected(t *testing.T) {
	runVerificationTest(t, func(t *testing.T, dir string, config MptConfig, roots []Root) {
		if config.HashStorageLocation != HashStoredWithNode {
			return
		}
		_, _, _, _, encoder := config.GetEncoders()

		modifyNode(t, dir+"/values", encoder, func(node *ValueNode) {
			node.hash[12]++
		})

		if err := verifyFileForest(context.Background(), dir, config, rootsFromSlice(roots), NilVerificationObserver{}); err == nil {
			t.Errorf("Modified node should have been detected")
		}
	})
}

func TestVerification_MissingCodeHashInCodeFileIsDetected(t *testing.T) {
	runVerificationTest(t, func(t *testing.T, dir string, config MptConfig, roots []Root) {
		encoder, _, _, _, _ := config.GetEncoders()

		missingHash := common.Keccak256([]byte{2})

		modifyNode(t, dir+"/accounts", encoder, func(node *AccountNode) {
			node.info.CodeHash = missingHash
		})

		err := VerifyMptState(context.Background(), dir, config, rootsFromSlice(roots), NilVerificationObserver{})
		if err == nil {
			t.Errorf("missing hash in code file should have been detected")
			return
		}
		got := err.Error()
		want := fmt.Sprintf("hash %x is missing in code file", missingHash)
		if !strings.Contains(got, want) {
			t.Errorf("unexpected error, got: %v, want: %v", got, want)
		}
	})
}

func TestVerification_DifferentHashInCodeFileIsDetected(t *testing.T) {
	runVerificationTest(t, func(t *testing.T, dir string, config MptConfig, roots []Root) {
		testHash := common.Keccak256([]byte{1})
		byteCode := []byte{2}
		codes := map[common.Hash][]byte{
			testHash: byteCode,
		}
		if err := writeCodesForTesting(codes, filepath.Join(dir, "codes.dat")); err != nil {
			t.Fatalf("failed to write code file")
		}

		err := VerifyMptState(context.Background(), dir, config, rootsFromSlice(roots), NilVerificationObserver{})
		if err == nil {
			t.Errorf("different hash in code file should have been detected")
			return
		}

		got := err.Error()
		want := fmt.Sprintf("unexpected code hash, got: %x want: %x", common.Keccak256(byteCode), testHash)

		if !strings.Contains(got, want) {
			t.Errorf("unexpected error, got: %v, want: %v", got, want)
		}
	})
}

func TestVerification_ExtraCodeHashInCodeFileIsDetected(t *testing.T) {
	runVerificationTest(t, func(t *testing.T, dir string, config MptConfig, roots []Root) {
		ctrl := gomock.NewController(t)
		observer := NewMockVerificationObserver(ctrl)

		testHash1 := common.Keccak256([]byte{1})
		testHash2 := common.Keccak256([]byte{2})
		codes := map[common.Hash][]byte{
			testHash1: {1},
			testHash2: {2},
		}

		var triggered bool
		observer.EXPECT().StartVerification()
		observer.EXPECT().EndVerification(nil)
		observer.EXPECT().Progress(gomock.Any()).Do(func(msg string) {
			if strings.Contains(msg, fmt.Sprintf("Contract %x is not referenced", testHash2)) {
				triggered = true
			}
		}).AnyTimes()

		if err := writeCodesForTesting(codes, dir+"/codes.dat"); err != nil {
			t.Fatalf("failed to write code file")
		}

		if err := VerifyMptState(context.Background(), dir, config, rootsFromSlice(roots), observer); err != nil {
			t.Errorf("found unexpected error in fresh forest: %v", err)
		}

		if !triggered {
			t.Errorf("extra hash in code file should have been detected")
		}
	})
}

func TestVerification_UnreadableCodesReturnError(t *testing.T) {
	runVerificationTest(t, func(t *testing.T, dir string, config MptConfig, roots []Root) {
		// create code file
		if err := writeCodesForTesting(nil, filepath.Join(dir, "codes.dat")); err != nil {
			t.Fatalf("failed to create codes file: %v", err)
		}
		// corrupt it
		f, err := os.OpenFile(filepath.Join(dir, "codes.dat"), os.O_APPEND|os.O_WRONLY, os.ModeAppend)
		if err != nil {
			t.Fatalf("failed to open codes file: %v", err)
		}
		if _, err = f.Write([]byte{1}); err != nil {
			t.Fatalf("failed to open write to codes file: %v", err)
		}
		if err = f.Close(); err != nil {
			t.Fatalf("failed to close codes file: %v", err)
		}

		if err = VerifyMptState(context.Background(), dir, config, rootsFromSlice(roots), NilVerificationObserver{}); err == nil {
			t.Errorf("unreadable code file should have been detected")
			return
		}

		got := err
		want := io.ErrUnexpectedEOF
		if !errors.Is(got, want) {
			t.Errorf("unexpected error, got: %v, want: %v", got, want)
		}
	})
}

// Regression test: the pre-KVFile implementation served a missing code file
// as an empty code collection; moving to KVFile-based storage must not change
// this behavior.
func TestVerification_MissingCodeFileIsTreatedAsEmptyCodeCollection(t *testing.T) {
	runVerificationTest(t, func(t *testing.T, dir string, config MptConfig, roots []Root) {
		require := require.New(t)
		require.NoError(os.Remove(filepath.Join(dir, "codes.dat")))

		// A missing code file is treated as an empty code collection: the
		// codes referenced by the accounts must be reported as missing.
		err := VerifyMptState(context.Background(), dir, config, rootsFromSlice(roots), NilVerificationObserver{})
		require.ErrorContains(err, "is missing in code file")
	})
}

func TestVerification_PassingNilAsObserverDoesNotFail(t *testing.T) {
	runVerificationTest(t, func(t *testing.T, dir string, config MptConfig, roots []Root) {
		_ = VerifyMptState(context.Background(), dir, config, rootsFromSlice(roots), nil)
	})
}

func TestVerifyFileForest_PassingNilAsObserverDoesNotFail(t *testing.T) {
	runVerificationTest(t, func(t *testing.T, dir string, config MptConfig, roots []Root) {
		if err := verifyFileForest(context.Background(), dir, config, rootsFromSlice(roots), nil); err != nil {
			t.Errorf("found unexpected error in verification: %v", err)
		}
	})
}

func TestVerification_DifferentExtraHashInCodeFileIsDetected(t *testing.T) {
	runVerificationTest(t, func(t *testing.T, dir string, config MptConfig, roots []Root) {
		testHash := common.Keccak256([]byte{3})
		codes := map[common.Hash][]byte{
			testHash: {2},
		}
		if err := writeCodesForTesting(codes, filepath.Join(dir, "codes.dat")); err != nil {
			t.Fatalf("failed to write code file")
		}

		err := VerifyMptState(context.Background(), dir, config, rootsFromSlice(roots), NilVerificationObserver{})
		if err == nil {
			t.Errorf("different extra hash in code file should have been detected")
			return
		}
		got := err.Error()
		want := fmt.Sprintf("unexpected code hash, got: %x want: %x", common.Keccak256([]byte{2}), testHash)

		if !strings.Contains(got, want) {
			t.Errorf("unexpected error, got: %v, want: %v", got, want)
		}
	})
}

func TestVerification_HashesOfEmbeddedNodesAreIgnored(t *testing.T) {
	// Construct an MPT with some embedded nodes. For this we need some keys
	// with their hashes sharing a long common prefix. The hashes of the
	// following keys have a 4-byte long common prefix.
	var key1, key2 common.Key
	data, _ := hex.DecodeString("965866864f3cc23585ad48a3b4b061c5e1d5a471dbb2360538029046ac528d85")
	copy(key1[:], data)
	data, _ = hex.DecodeString("c1bb1e5ab6acf1bef1a125f3d60e0941b9a8624288ffd67282484c25519f9e65")
	copy(key2[:], data)

	var v1 common.Value
	v1[len(v1)-1] = 1

	dir := t.TempDir()
	forestConfig := ForestConfig{Mode: Mutable, NodeCacheConfig: NodeCacheConfig{Capacity: 1024}}
	forest, err := OpenFileForest(dir, S5LiveConfig, forestConfig)
	if err != nil {
		t.Fatalf("failed to start empty forest: %v", err)
	}

	root := NewNodeReference(EmptyId())

	addr := common.Address{}
	root, err = forest.SetAccountInfo(&root, addr, AccountInfo{Nonce: common.ToNonce(1)})
	if err != nil {
		t.Fatalf("failed to create account: %v", err)
	}

	root, err = forest.SetValue(&root, addr, key1, v1)
	if err != nil {
		t.Fatalf("failed to set value for key1: %v", err)
	}

	root, err = forest.SetValue(&root, addr, key2, v1)
	if err != nil {
		t.Fatalf("failed to set value for key2: %v", err)
	}

	hash, _, err := forest.updateHashesFor(&root)
	if err != nil {
		t.Fatalf("failed to compute hash for trie: %v", err)
	}

	if err := forest.Close(); err != nil {
		t.Fatalf("failed to close trie: %v", err)
	}

	// Run the verification for the trie (which includes embedded nodes).
	if err := verifyFileForest(context.Background(), dir, S5LiveConfig, rootsFromSlice([]Root{{root, hash}}), NilVerificationObserver{}); err != nil {
		t.Errorf("Unexpected verification error: %v", err)
	}
}

func TestVerification_ForestVerificationObserverReportsError(t *testing.T) {
	runVerificationTest(t, func(t *testing.T, dir string, config MptConfig, roots []Root) {

		ctrl := gomock.NewController(t)
		observer := NewMockVerificationObserver(ctrl)

		gomock.InOrder(
			observer.EXPECT().StartVerification(),
			observer.EXPECT().Progress(gomock.Any()).MinTimes(1),
			observer.EXPECT().EndVerification(gomock.Not(nil)),
		)

		encoder, _, _, _, _ := config.GetEncoders()

		modifyNode(t, dir+"/accounts", encoder, func(node *AccountNode) {
			node.info.Balance = amount.Add(node.info.Balance, amount.New(1))
		})

		if err := verifyFileForest(context.Background(), dir, config, rootsFromSlice(roots), observer); err == nil {
			t.Errorf("Modified node should have been detected")
		}
	})
}

func TestVerification_VerificationObserverReportsError(t *testing.T) {
	runVerificationTest(t, func(t *testing.T, dir string, config MptConfig, roots []Root) {
		ctrl := gomock.NewController(t)
		observer := NewMockVerificationObserver(ctrl)

		gomock.InOrder(
			observer.EXPECT().StartVerification(),
			observer.EXPECT().Progress(gomock.Any()).MinTimes(1),
			observer.EXPECT().EndVerification(gomock.Not(nil)),
		)

		encoder, _, _, _, _ := config.GetEncoders()

		modifyNode(t, dir+"/accounts", encoder, func(node *AccountNode) {
			node.info.Balance = amount.Add(node.info.Balance, amount.New(1))
		})

		if err := VerifyMptState(context.Background(), dir, config, rootsFromSlice(roots), observer); err == nil {
			t.Errorf("Modified node should have been detected")
		}
	})
}

func TestVerification_VerifyValidMptState(t *testing.T) {
	runVerificationTest(t, func(t *testing.T, dir string, config MptConfig, roots []Root) {
		if err := VerifyMptState(context.Background(), dir, config, rootsFromSlice(roots), NilVerificationObserver{}); err != nil {
			t.Errorf("found unexpected error in fresh mpt: %v", err)
		}
	})
}

func TestVerification_CanInterrupt(t *testing.T) {
	t.Parallel()
	type verifyFunc func(context.Context, string, MptConfig, iter_utils.ResultSeq2[uint64, Root], VerificationObserver) error
	tests := map[string]verifyFunc{"VerifyMptState": VerifyMptState, "VerifyFileForest": verifyFileForest}

	for name, verify := range tests {
		runVerificationTest(t, func(t *testing.T, dir string, config MptConfig, roots []Root) {
			ctx := newCountingWhenDoneContext(context.Background(), 10_000_000)
			if err := verify(ctx, dir, config, rootsFromSlice(roots), nil); err != nil {
				t.Errorf("%v: found unexpected error: %v", name, err)
			}

			for i := 0; i < ctx.count; i++ {
				ctx := newCountingWhenDoneContext(context.Background(), i)
				if err := verify(ctx, dir, config, rootsFromSlice(roots), nil); !errors.Is(err, interrupt.ErrCanceled) {
					t.Errorf("%v: found unexpected error: %v", name, err)
				}
			}

			// Make sure database was released
			ns, err := openVerificationNodeSource(t.Context(), dir, config)
			if err != nil {
				t.Fatalf("%v: failed open node source: %v", name, err)
			}

			err = ns.Close()
			if err != nil {
				t.Fatalf("%v: failed to close node source: %v", name, err)
			}
		})
	}
}

// countingWhenDoneContext is a context.Context that counts the number of times Done is called, and signals done only
// when the threshold is reached.
type countingWhenDoneContext struct {
	context.Context
	count     int // count the number of executions checking done
	threshold int // when this threshold is reached, signal done from this point onwards
	done      chan struct{}
}

func newCountingWhenDoneContext(ctx context.Context, threshold int) *countingWhenDoneContext {
	return &countingWhenDoneContext{
		Context:   ctx,
		threshold: threshold,
		done:      make(chan struct{}),
	}
}

func (c *countingWhenDoneContext) Done() <-chan struct{} {
	if c.count == c.threshold { // equality to close only once
		close(c.done)
	}
	c.count++
	return c.done
}

func runVerificationTest(t *testing.T, verify func(t *testing.T, dir string, config MptConfig, roots []Root)) {
	t.Helper()
	for _, config := range allMptConfigs {
		t.Run(config.Name, func(t *testing.T) {
			t.Parallel()
			t.Helper()
			dir := t.TempDir()
			roots, err := fillTestForest(dir, config)
			if err != nil {
				t.Fatalf("failed to create example forest: %v", err)
			}

			err = fillTestCodeFile(filepath.Join(dir, "codes.dat"))
			if err != nil {
				t.Fatalf("failed to create example codes file: %v", err)
			}

			verify(t, dir, config, roots)
		})
	}
}

func fillTestCodeFile(filename string) error {
	codes := make(map[common.Hash][]byte)
	codes[common.Keccak256([]byte{1})] = []byte{1}
	return writeCodesForTesting(codes, filename)
}

func modifyNode[N any](t *testing.T, directory string, encoder stock.ValueEncoder[N], modify func(n *N)) {
	t.Helper()
	stock, err := file.OpenStock[uint64](encoder, directory)
	if err != nil {
		t.Fatalf("failed to open stock")
	}

	ids, err := stock.GetIds()
	if err != nil {
		t.Fatalf("failed to get stock ids: %v", err)
	}

	idx, found := getFirstElementInSet(ids)
	if !found {
		t.SkipNow()
	}

	node, err := stock.Get(idx)
	if err != nil {
		t.Fatalf("failed to load node from stock: %v", err)
	}

	modify(&node)

	if err := stock.Set(idx, node); err != nil {
		t.Fatalf("failed to update node: %v", err)
	}

	if err := stock.Close(); err != nil {
		t.Fatalf("failed to close stock: %v", err)
	}
}

func fillTestForest(dir string, config MptConfig) (roots []Root, err error) {

	forestConfig := ForestConfig{Mode: Immutable, NodeCacheConfig: NodeCacheConfig{Capacity: 1024}}
	forest, err := OpenFileForest(dir, config, forestConfig)
	if err != nil {
		return nil, err
	}

	root := NewNodeReference(EmptyId())
	for i := range N {
		addr := common.Address{byte(i)}
		root, err = forest.SetAccountInfo(&root, addr, AccountInfo{Nonce: common.ToNonce(1), CodeHash: common.Keccak256([]byte{1})})
		if err != nil {
			return nil, err
		}
		for j := range N {
			root, err = forest.SetValue(&root, addr, common.Key{byte(j)}, common.Value{byte(i + j + 1)})
			if err != nil {
				return nil, err
			}
		}
		err = forest.Freeze(&root)
		if err != nil {
			return nil, err
		}
		hash, _, err := forest.updateHashesFor(&root)
		if err != nil {
			return nil, err
		}
		roots = append(roots, Root{
			NodeRef: root,
			Hash:    hash,
		})
	}

	return roots, forest.Close()
}

func isDirectory(path string) bool {
	info, err := os.Stat(path)
	if err != nil {
		return false
	}
	return info.IsDir()
}

func getFirstElementInSet(set stock.IndexSet[uint64]) (uint64, bool) {
	for i := set.GetLowerBound(); i < set.GetUpperBound(); i++ {
		if set.Contains(i) {
			return i, true
		}
	}
	return 0, false
}
