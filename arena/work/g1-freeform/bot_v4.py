"""g1-freeform: range-tracking, frequency-learning exploitative bot for Ante Up.

Idea: keep a Bayesian-style range for the opponent (169 classes preflop, 1326 combos
postflop). Each opponent action narrows the range by matching the frequency with which
THIS opponent takes that action in that spot (learned online, with priors): aggressive
actions keep the top share of the range, calls keep the middle band, checks the bottom,
blended with a learned 'noise' share beta (estimated from showdowns) so random players are
not over-read. Every decision is an EV comparison of check/call/fold and a few bet sizes,
using equity vs the range (exact matrix preflop, exact on the river, Monte Carlo on
flop/turn) and the opponent's learned fold/call/raise frequencies for that spot.
"""
import math
import random

import numpy as np

from pokerlab.engine import Action
from pokerlab.cards import eval_hand, hand_class
from pokerlab.lab.api import preflop_percentile

EQHEX = "80e2dedfdde1dfe0e2dedee0e0edd2d4d3d1d3d6d6d6d5d9d9d8edded1cdced0d3d5d4d6d6d4d8ebddd9cfcacaced1d4d2d5d5d6e9dcd8d4cfc9cccdd0d3d3d3d5eeded9d5d1cec7cbcdd0d4d4d5eee1dcd8d2d0cec5cacdd1d4d4eee0e0dad6d3d0cdc5caced2d5eedfdededbd7d3cecfc6c8ced2ebe0e0dededbd6d4cfcfc9cdd3ebe1e0e0dfdfdcd8d4d3cfcfd4ece2e2e0e0e0dfdcd8d8d9d1d5eee3e2e2e0e1e1e1dcdddddfd280b6b4b5b5b5b7b3b1b2b3b78657b9b8b6bab9b7bab8b8b9bcc1c175a1a2a6a8a9a7a8a7abaabec2aa769e9fa3a5a8a8a9aba8bfbea8a576a0a0a3a7a8a7a8a9c0c4ada9a779a09ea2a5a7a9a6c0c3afaba9a87a9ca0a0a3a9a7bec3b1adaaa7a27a9ba0a2a4a7bec2aeb1aba9a5a3799e9ea4a2bcc5b0afafacaaa6a47a9d9fa4bdc5b2b1b0aeaca9a6a47d9fa3bfc7b2b1b0afafaca9a7a97fa5c0c9b4b1b2b1b1b0abaaaaac8080b7b4b4b0b4b2b0b6b4b24c52b59f9da2a1a09ea1a4a3a285c155b2b2b8b5b8b8b9bbbdbdc0a4bd759ea1a3a7a9a6a9a9adbfa3bca5769e9fa2a6aba7aaa9bea7c1a9a6789ca2a1a3a7a7abc1abc2aba7a7799c9d9fa4a8a6bea9c4adaba8a47b9b9fa4a3a8bfa9c2b0aca8a5a37a9ba0a3a3baa8c3b1b0ada9a7a37b9ea1a3bdaac4b1afb0adaba5a37ea0a6bdaac7b2b0b0b1aeaca5a97ca5bcabc7b2b2b1b0b0aeaaacab8480b4b2afafb2adb0b1b34c5196b7a19da3a1a2a1a4a6a54e9e52b0999ba0a0a1a2a4a4a587c0bd58afb3b4b4b8bbbabcbebba5a2ba75a0a1a3a7aaabaaaebea8a6bea67a9da29fa5aaababbcaba8bca9a6779e9ea3a2aba7bba9abbfaca7a57b9fa0a3a8a8bca9a9c4afaaa7a47ea1a1a3a6b8aaa8c3b0ada9a6a67b9e9fa2baaaa9c5b2b1adaba8a57ea0a2baababc4b1b1afacaca7a97fa7bcacaac6b4b3b3afafaaacad7f80b1b1aeb1a9adaeaf4d549b94b7a3a2a1a2a2a3a1a64e9c5395b09ea3a5a2a4a4a5a7509e9b52b09a9ea0a0a2a3a4a386c0bcb85aafafb4b5b8b9bbbcbca8a5a2ba799ea2a3a5a8a9aabaaca7a3b8a577a1a2a0a7a9a8b9a9aaa7bda8a37b9fa1a4a6abb9aba8aabfaaa6a47c9fa0a4a8b7aaaaa9c3afa9a9a57d9ca1a2b6aba9abc4b2afaaa8a57ca1a4b9abaaabc6b2b0aeaca9a980a5b8adabacc6b1b4b2afabacad8280a9aaa9a6a7a6a74c51939494b4a09f9d9fa0a19f4b99528f90b19ea19f9e9f9fa04f9996548eaf9b9d9e9ca19ca34f98969451aa95999b9d9da0a186c1bcb7b558adafb2b8bcbbbbb4a8a7a29eb6749fa0a0a4a7a8b3a7a6a3a1b9a4779d9ea4a7a7b3a5a8a5a4bda6a3769b9da5a4b0a6a7a5a5c0aaa7a27b9c9ca2b1a8a9a8a6c5acaca7a67da0a4b1a7a8a7a7c4b2aeaaa6a97da3b1a8a8a6a8c6b1b4aeababac7d80a4a5a2a0a2a14e4d90929292b8a09e9f9fa19e4e9953919092b5a0a19da0a29d529895528d94b19ea19ea0a19f52979793518bae9d9a9fa1a19f589d9a989553ab9a9b9fa29ea486c4bfbbb7b755aeb0b2b5b9bcada7a9a4a3a0b6769da0a0a5aaafa6a6a9a4a2b9a5769da1a4a8aaa8a8a6a7a6bda5a27b9ca1a4aba7a7a7a7a8bfaba8a57ea2a2aca7a9a9a8a8c5adaba8a87fa6aca9a8a7a7a8c6b2afababad83809d999d989e4e5492938f9698b8a2a1a0a1a04e99528f8b9094b59fa0a39ea2539892518c9192b49f9f9fa2a052999593508f8fb29da19f9ea35a9d9997955491b09e9ca0a29e5ea09b99969754a8999e9ea2a287c3c3bebbb8b657adb0b5b8bda5a6a7a7a2a29eb5759c9ea3a4a4a8a6a7a6a5a2baa3779da3a4a4a8a7a6a6a8a6c0a7a37ba3a3a3a8a6a8a6a8a9c4ada8a77da4a4aaa9a9a6aba9c6afacabae7e808f8d91944c54918f91949598b69fa19ea04f98518c8a909598b7a1a1a19f4e989451898f9494b89fa0a0a153989490538d9093b2a29e9d9f599c989593528e90b3a1a09f9f609d9c979695538faf9b9ea1a0669e9f9a9a999555a7989ca0a286c1c3c3bdb9b7b458abaeb4bc99a9a8a5a5a5a29fb6779fa0a399a8a7a7a7a7a5a2bca3799fa39ba9a7a6a5a7a8a7bfa9a67d9f9ba7a8a7a5a8a7a8c3abacad7f808d8d8e505492909295989a96b9a2a1a65499548e8f90959a97b6a4a2a5539895538f91959597b8a0a2a45696949156898f9393b6a1a3a25c9d999891578f9092b5a5a5a1629e9c989696589091ae9fa3a1699fa09d9998955590ad9ca0a474a09f9f9a9a989356ac9ba0a286c3c2c2c1bebbb7b45db2b4b995abaaa9a9aaa6a7a4bd7ba3a894abaaaca8aaaba8a7bdac7ca895acaaaba7a8aaaaa9c2afb0808087874f55918f919599949899b7a7a24f9a55918c8f9495959bb8a1a5529c95558b9292949698baa2a256989592538b8c93949ab6a2a15c9b989590548c8f9394b6a2a3639e9c97969255908f95b4a29f699f9e9c989393598d93b1a3a0749f9c9d9b9996945792ae9fa279a1a19f9e9c9b999857ae9d9e86c5c2c3c1c3bdbbbab85fb5b78fababaaa9a9aaa7a6a3c07ba88facabaaa9aaa8aba9a7c4b07d80874e53909291969695959a9bbaa54f99548e8e8f9397979b99b7a3529896548a8e8d94959a98b7a355979391548e8f8f949898b79f5d9a989691568b8f939898b8a1619e9a96959353898e919ab3a16b9d9d9b989691568c9294b4a0739e9e9c9b999492568e94b2a278a19f9fa09d9798965590b49e7fa2a2a1a0a09d9d9a9657b49d86c5c5c2c3c2c1bfbdbbbd61b98daaa9a9a8a9a8aca7a7a6c17e804f5390929196969894989a99bb4d9853919090929993979899b54f9a95528a8d9291949b979db855979391528b8d8e90979699b85c9c989592548b8e8f959799b7639c9a979693568c8f919594b7689c9c9995958f558b909291b7719c9c9a99959290568d8f94b477a09f9f9e9c9a9693558f94b67ea0a09fa0a19b9a95945694b37fa3a19f9e9fa19c9b989958b985c4c4c3c3c1c0c3bec1c0c263804cb4b3b3b6b6b6b5b6b7bbbbbfbf6e9d9a9fa1a4a1a2a4a5a7bdbea76e979b9f9fa1a0a3a4a2bdbca5a16e979a9c9ea2a1a3a6bdc3a8a4a1729a9a9b9fa1a2a2bcc2aba6a4a37395999c9ea1a2bcc1ada8a5a29f7293989b9ea3bcc1ababa7a6a19e73959a9a9fbac2adacaca8a6a19f73969a9ebac3aeacacaca9a6a29f759b9dbbc5afaeacacacaaa5a2a378a0bdc7b0afafadadacaaa7a7a87980d9dbdcdbe1dfe0e2e1e2e4b7e9d2d2d2d1d4d6d3d3d6d5d6b6e9dccfcccdced2d4d5d5d5d6b5e8dcd6cfc9cbcccfd4d3d4d4b7eaddd8d3cdc7cbcccfd4d3d7b6efddd9d3d2cdc6c8cdd1d6d5b6eee0dcd7d4d1cec5c9cdd1d6b8eddfe0dbd6d4cfcec5c9cdd2b3eededededbd7d2cecdc6c9ccb3f0e0dfdededbd7d4cfcdc9ceb5f0e1e0e0dfe0dbd9d4d4cfd0b6f2e1e2e0dfe0e0ddd9dadad280b6b7b5b6b4b4b1b3b7b84b8659b3b1b7b8bab9b8b6b9b96fc1bf76a0a3a7a7adacaaaaaf6fbdbea977a0a2a6a7abaaabab74bebfaca777a0a3a5a6aaa8ab75bec5adaba67ca29fa4a5aba975c0c5b0ada8a87c9da3a3a6a875bec2b1afaba8a77c9aa0a3a473bec4b4b1adaaa8a37b9da2a573bfc4b2b2b1aea9a8a57ca0a474c2c5b3b3b2b1aeaba7a77fa474c1c5b4b4b2b0b0b0abacad8580b4b4b3b5b3b1b4b4b6684f52b29d9fa3a7a4a2a4a6a64c86c05cb1b5b8b7b7b9b6bbb86fbda5bb749ea5a6a9aaaaabad73bca8bca877a0a2a8a3a9aaa974beaabfaaa87b9fa5a2a9a7aa77beabbfada8a67d9fa0a3a3ab77bcabc3afaaa8a77fa0a3a5a774bcabc2b3aca9a8a57da1a3a475bcacc4b3b0adaba9a582a4a876beaec5b3b1b2adada8a981a475c0adc5b4b4b2b1afaaadaf8580b2b2afb1b0b2b1b269505195b5a1a3a4a1a3a3a6a567509f53b09ca1a0a6a3a4a8a94e86bebc5db0b5b2b5b7b7baba73baa8a6b87aa1a1a2a5aaa9a975bcaba7bda87a9d9fa2a8aba975bdadabbbaba77d9e9ea1a8a976bbababbfaca9a47e9fa1a4a476baadabc1aeaba7a5809ea2a675baadadc4b1b1aaa9a681a3a477bdaeaec5b1b2aeacaaaa83a576bdaeaec7b3b2b0b0adadaf8380abb0aaadabaaac664d529092b5a1a3a1a1a1a3a2644e99508eb09ea1a19e9fa3a36252999452aa9a9a9ea2a3a0a24c86bcbdb758b1b3b4b5b9b8ba71b5a8a5a2b9769ea0a2a6aba971b5aaa7a3b9a5789ea0a1a6a871b5a9aaa6bca8a37b9fa4a3a371b5a7a8a8bfaaa6a47c9da0a173b5a9a8a8c4aeaba8a480a0a673b7a8a9aac3b1aeaca8a87fa473b7acabaac4b2b0aeabacac8280a7a4a3a4a5a7624e50908d93b39fa19d9e9e9e644f964f8d8fae9ea09e9f9fa2625094934f8dab9a9ca19fa19e665899999450aa97989f9f9fa24986bebcb6b557adadb1b4bcbb6dada8a5a3a0b4769c9fa3a7a96eada7a8a4a1b8a3769a9ea3a76fada4a6a6a3bca6a4799da0a36fada6a7a7a7bfaaa6a37aa2a470afa8a9a8a5c3ada9a6a87da470afa6a7a8a6c3b1aeaaabac80809c9c9d9b9e664f4f8d8e9194b89c9fa1a1a1654f95508b9293b39fa19da1a164539491508b8fb09da0a09fa266579997944f8fae9d9ea09c9f655e9c99969854ac999b9f9fa44a86c2bdbab7b455aaadb3b3ba6ea6a6a8a4a1a1b6789ca1a5a86fa6a5a6a7a6a2b9a4789ea0a56ea5a7a6a6a8a5bca8a47ba1a670a6a6a6a6a8a9c0aca7a97fa471a6a9a8a8a7a9c4b0aaabad818092979795654f508f8f909497b6a19fa09f63519351888f9296b69fa09c9f63549692518c8c95b29e9fa3a068589a9493548f90af9d9fa19f665e9c9898955491b09b9c9e9d65689f9d9a979654aa989c9da34a85c3c1bfbab6b45aacafb2b66c9da9a7a7a5a29fb5769c9da36e9da7a7a7a8a6a1baa37ca1a5719ea7a5a5a6a7a8bda7a87ca3719da7a7a8a7a9a8bfababad80808e8e8d644e518b8d91949697b6a0a3a3644f9352898f919594b5a09fa065529491518b8e9296b6a0a29e665999968f508b8d90b29f9fa167609a989594558d8faf9ea0a166679f9a989694568ea99c9da367709e9e9b9a979555ab99999e4786c0c0c0bcb8b8b45baeb0b16c94a8a8a7a7a6a3a0b479a0a66b95a7a7a6a8a9a6a5b9a87ba66d95a9a7a8a5a8a9a6bdabad7e808785644e508d8d919597989cb3a1a16251944f8a8e8d949697b59da26552929050878d919398b39da26457979391518a8d8d92b3a09d65609a979492528c8f90b39f9e64679d9b989292558a8fae9da2646fa09f9b979794558fad9a9f61789f9d9e9a9a969655ab999e4986c1c1bfc0bdb9b6b35db1b46c8ea9a8a7a5a7a5a3a0ba7ba46d8fa8a9a5a5a7a7a5a4beac7e8086624c508b8d939098949795b29f624e954f89928c93959596b5a2615194904e888c92909496b4a06757969492518c8d909493b89e645f9897939252898c9197b59f66679c98979393528c8f90b1a0676f9d9d9b989493538e92b09c61779f9c9d9a989595548cac9b627e9e9e9e9c9a98969558ac9b4986c3c1c0c0c2bebbb8b85fb46c8fa9a7a5a7a6a8a5a1a2be7c80604b4d8c8d90949494959895b5624b934f8c8b929196909797b7604f94904f878b8f92929693b7645797959251898b90929596b5645d9998929353888c8f9494b462659c9996938e538c8e8d94b3646f9c9a99969490528d8d92b661779b9b9b98969393558d90b1637f9d9b9a9b9a9697935690b1637f9d9f9d9b9f9b98989557b44685c3c2c1bfc1bebeb9bbbb5f80bd4eb0afb5b3b8b4b8b8babbbda1b96f979a9ea1a2a3a3a5a5bc9fb8a26d989a9e9fa3a3a4a5bca4bfa4a271999a9aa0a1a0a3bba5bea7a4a07299989b9fa3a1bba4c1aaa7a3a17395989da0a2bca3c2ada9a5a29f74959a9c9eb7a5c2adada9a4a29e7696989ebaa5c3adadaca8a7a2a077999fb9a7c5aeaeacacaaa6a3a3789ebca8c6afafacacada9a5a7a8798050b4b1b2b7b5b5b6b6b7b967bdbc6e9b9da0a3a7a5a5a6a665bbbca56f9c9da0a2a5a5a4a56bbdbea8a5729b9c9c9fa3a5a36dbcc1aaa7a4759c9a9da0a4a26dbbc1aca9a6a575989a9d9fa46cbcc0aeaca7a3a076979a9d9f6bbcc1afada9a6a3a07795999c6cbdc3b0aeaca9a7a3a0789b9e6cbfc3b0aeacadaba8a4a47ba06bbfc4b1b0aeaeaeaaa7a8aa7b80d8d3dadee1dedfe3e2e2b7b6e3d2d1d0d1d3d4d5d5d6d7b6b6e2dbd0d0cecfd1d6d2d4d7b6b7e7dcd7d0cbcacdcdd5d5d6b7b9ebdcd8d3cec7c9ced2d5d4b8b7eedcd9d4d1cec6caced1d7b6b6ede1dbd7d5d1cec5cacfd4b3b5eddedfdbd6d5cfcec6cccdb4b7efe0dfdfdbd8d4cfcecbcfb6b9f0e1e0dfe1ddd8d4d5d1d1b6baf1e2e2e0e0e1ded9dadad080b2b3b5b3b1b1b3b3b5504d865cb5b2b6b7b8b7bab8bc7170bbbe76a5a6a9abadaeb0af7674bbbeac79a3a3a4a9adadaa7776bdc0ada97ea3a3a1a8abac7a79bec3b0aba980a2a0a6a9af7979bec3b3adaba9819da0a5a87778bcc2b7b1ada9a6829fa1a77878bdc3b5b4afabaaa683a2a67979c0c6b4b4b1afaea9ab86a7797ac0c6b7b4b3b3afacaeaf8580adadb5b1b0adb1b16c685155b3a3a1a3a4a4a5a6a84f4d86bd5db1b1b7b5b6b9b9bc7674baa7ba7aa2a5a5a9ababaf7678baabbca97ca2a2a5a7aaac7878baacc1aca8809fa3a4aaac7878bbafbfafa9a884a1a3a5a87879bbafc2b0ada9a6849fa3a47779bbadc3b4afaca8a685a1a3787bbbb0c3b3b4b0aea9a987a6797abfb0c4b6b4b4b1acadb08880afaea9abada9aa67644e5292b5a0a0a2a3a3a4a46663509853b19ca0a4a3a4a2a5504c86bcb95cafb3b3b8b7b7bb7473b5a7a4b877a1a1a5a8aaa97475b6aaa4bca57a9ea2a4a7ab7674b6aba9bca9a67c9da0a3a67475b4abacbdada7a67f9da1a37675b5adabc2b0abaaa783a1a47576b8acabc3b2aeaca6aa81a47576b7abadc6b3b3aeabadac8380a7a8a4a4a5a867664f548e92b49ea1a0a2a4a265625096518fb09d9fa0a0a5a16965579a9850ac9c9fa1a3a4a24c4e86beb9b45caeaeadb5bcb67171aea9a3a0b77a9c9fa3a7aa7070ada9a7a4b7a5799d9ea3a87171aea6a9a6bba8a47b9ca1a27372afa8a9a9bfaba6a37da2a37373b0aaaaaac2b0aba9a881a67376afa9a9aac1b1afacaaaf83809b9b9e9e9f64624d4e8a8e92b1a19ea0a19f636152914f8d8fb09ea09d9e9d6663579694518fae999e9f9da265645c99969551ad989d9da0a14a4c85bebab6b558aaaeb0b3b76e6ca6a8a4a2a0b5779b9fa2a56e6ea6a7a7a5a0b7a4769d9fa26e6fa4a6a5a7a5bda8a27ca0a37070a6a6a6a6a9beaba7a87da17071a8a8a9a8a7c3b0aaabad7f8092949195656251508b8e9294bba19da29e63625390508c9092b2a1a0a29f6866589592518d93af9ea09ea167675e979793538eae9b9ea0a26566689d9a979654aa989e9e9e4b4b86bfbcbab6b25aabaeb6b66e6c9ca6a6a4a1a0b3789d9fa471719ea5a7a8a6a3b8a47da1a270709ca6a7a8a7a6bea7a67da571709ea7a8a8a9a9beabadad7f808d8f8c646251508a90929499b49fa4a36561539150878c9393b9a29ea26764589593538b918fb19ea1a067685f989692538c8fad9f9ca16767689b9896955790aa9e9fa36766709f9b9a969558aa979d9f4b4c86c1bfbdb9b6b35cabadb36b6f94a8a8a7a6a4a0b47ba0a36d6e95a6a7a8a9a7a3b7a77ca46e7096a7a7a8a7aaa7bdacac7e80868663625050898c90969696b5a1a1646253914e8b8e939598b59ea0656357929151898d8f94b39ca166685e979490558d8f94b39e9e6668679b989494548e90af9ea067646f9f9a989595558aaf9ba06166789d9d9c98999554a9989d494b87c1bfbfbbbab6b35aafb26c6f8ea9a7a6a8a7a3a0b87da66d708fa9aaa8a7a9a4a2bcad7d808762624e4f878d9292949999b6a1626252904e8a8b91929698b5a0666557958f518c8c929298b59f67665c979591518a8e8f92b69e6766689a979492548d9191b09e66656f9d99979592558b90b19e6264779f9d9a979795548ba99a63667e9e9e9d9c9a979558ae9b484a85c1c1c0c0bbb8b5b55db36b6f8fa8a8a7a7a8a5a1a3bd7d8062604b4d8a8d929295969596b6625f4f91518b8d9292969697b366635795924f898d8f939598b565655d969390518b8c90929ab26665659995939153878d9092b667636f9d99969591548b9293b36263779d9c9a979592568a8eae63647e9f9c9b9a969894568fb164657ea09f9c9c9c9997995ab2494b85c1c1bfbfc1bcb8b9bb6080bdb94fabb0b1b2b6b5b7bbb9baa09cb66e989a9ca1a3a2a3a5b9a4a1bca27197999ca0a4a3a4baa7a4bba5a07295999ca0a4a3b9a4a4bea7a2a07497999c9fa4baa5a4c1aaa5a29f7597999da1b4a5a5c2ada9a6a2a074979a9db7a6a5c4aeacaaa7a3a0769a9fb7a7a7c4afadabaaa7a2a4789eb9a8a8c6b1adacadaba7a8a97a80bb50aeafb5b3b7b4b5b7b767baa1b9709d9c9fa2a5a5a7a86bbba4baa473999a9d9da3a4a66ebba6bfa8a375969a9c9fa3a26cbaa7bda9a4a175999b9c9fa46ebaa7c0aca7a5a177989c9ea26bb9a6bfafa9a6a3a079979b9f6cbaa7c1afaca9a6a3a07a9c9e6cbca9c3b0adaeaaa7a5a47b9e6dbda9c4b2aeadaeaba6a8a97d8054b1afb2b6b6b4b6b7b76a67babc72a19fa1a5a8a8a8aa6e6dbabca7739b9f9fa1a7a5a96f70babdaaa5779c9c9ea0a5a57171bbc1aca7a5799c9da0a2a67171bac0afa9a6a67a999ba0a16e70babfb2ada8a5a27c989b9e6f70bac1b1afaca8a5a17e9c9f7071bcc2b2b0afaca8a5a67ea17071bec4b3b1afafada8a8ab8180d0d6d9dee0dedee2dfb5b6b5ded1d1d2d1d1d5d5d7d7b9b8b6e4dbd1cdcccfd0d6d6d7b7b9b6e6dcd7cecacbcdd1d6d5b7b7b9ebdbd7d4cdc9caced2d6b7b9b9eeddd9d4d1cdc7c9d0d3b4b7b7ede0dcd7d3d0cfc6cbcdb3b9b9eee0e0dcd9d5d0ceccd0b6bab8eee1dfe1ddd9d5d5cfd0b6b9baf0e1e1e1e2dcd8d9dbd080afb2b3b2aeb1b1b354544e8561b4b3b2b6b6b9bab97a7774bbbe7da6a7a6adb0afb07a7b77bbbead7fa4a8a6a9afaf7b7b7abbbfaeac81a1a4a7a7ad7c7d7cbbc4aeadaa86a2a3a8a97c7c7cbbc1b4afacab84a0a3a77a7d7cbdc2b7b2b0aaa787a4a67d7e7dbdc3b5b6b1aeacaa89a87d7e7cbfc4b7b6b5b2b0aeaf8780aaa8abaaaaabae6c67665253b4a1a4a1a8a4a5a655524f86ba5eaeb3b5b0b5b5b9777673b4a6ba78a0a4a5a9aeaf777777b5a9baa77da0a1a2aaab797878b5acbeaca97ea2a2a6aa787978b5adbeadaaa781a1a2a5787a79b6acc2b2acaaa683a2a679787ab7adc1b5b2aea9ab83a7797979b6aec3b5b3b0acaeae8580a8a5a5a6a8a8696663545192b1a0a3a4a6a5a46b6866569852af9ba19fa4a2a551504e86bbb85cadb3b0b6b9b6747274b0a6a4b67a9ea1a6aaab757474b0aaa7baa87c9da4a2a8747473afaca8b9a8a67d9da3a5747576afadabbeacaba580a3a7757677b1acabc3b0aba9ab83a7757776b2aeadc1b3b0acadae85809f9f9da0a166646153518f92b29da2a1a3a36866635794538fad9d9fa1a4a46769665d999853aa9b9ea0a2a44e4f5086bcb9b45facacb3b5b8727370a7a6a5a1b77b9d9ea5a7737273a7a8a7a3b7a47c9c9fa3727371a8aaa8a6bba8a37ca4a4737472a7a7a9abbeada9a97fa8737573a9aaaaaac2afadadad838092939495645f5d52528b8e92b1a29ea19f6564615692528c8dad9e9fa09e6667615e9494538dad9a9e9ea0666465669a989455a8959d9d9f4c4c4c86bcb8b3b25ba7acb0b66e6f6d9ca8a6a1a0b2789ca0a3706f709da6a8a4a2b8a378a1a47070709da8a8a7a3bca7a87da77071719da5a7a8a8bdababab80808d8b9063615e4f4f8b8c9096b29ea2a0676563579052898f93b5a2a09f6668655e9492538d8faea0a3a064666866989593548fac9c9da4686867709a99989658a89b9f9f4a4d4d85bebdb7b4af5dabafb26c706f96a6a9a5a3a2b179a3a76c707296a7a7a8a5a4b7a97ca76e727296a8a7a8a9a8bcadac7e80858862615e5151898c939694b2a1a36663625691508a8e9393b29f9f6668655e948f52899193ad9fa267676666989493589092ad9e9e6567656f9b9a9693568fada09f656665789f9b98979658a8979a4c4b4c86bfbebcb7b6b25eb2b36e70708fa7a6a9a3a39eb67ba76e71718fa6a8a8a9a6a4bcac7c808462615d514d8b8b91929794b49e6562625690528a8d929599b69f6668645d929253888f9191b3a16666676797938f548d9094b0a3676666709a979294578c91af9d636463789f9c979595568ba79b6366667e9f9e9a98989558b09c4a494c86bfbfc0b9b8b5b55ab16d706f8fa8a7a7a8a5a2a1bb7c8061625c4e4d878c8e93979798b366635f559250868d8f929496b76667635d949053888d8d9291b265656564969390528b8c9092b86665656f98969392588d9092af646463779c99979391558b8eb06264657f9e9e9a989692588eb06168647e9d9e9e9b99969858b1494b4b87c0bebebfbbb6babb5e80bdb8b650adaeb0b1b5b8b8b9b9a4a19eb77198989ba0a3a2a4b7a7a4a1b8a171969a9ca1a3a3b6a6a6a4baa4a07496989da0a4b6a5a4a6bea6a3a074989b9da0b3a6a6a6c3aaa6a3a178979d9eb3a6a6a6c2adaaa7a3a1799b9eb5a7a6a7c4aeafa9a7a4a4799fb5a8a8a7c5afaeaeaaa8a8a97b80bdb852acb2aeb1b6b3b7b86bb8a5a1b673999b9ea1a4a4a56db8a6a3baa376989a9ea0a4a46db7a9a6baa5a27597999ea0a66cb6a7a8bea7a3a178999b9ea26eb7a7a8c0aba8a4a17b989aa06eb7a7a7c0afaba6a4a27b9b9e6db8a9a8c2aeaeaaa7a4a47da16dbaaaa9c4b0aeaeaaa8a8aa8080bb57aeb0b3b3b4b6b5b76e6cb8a4b8739d9ea0a3a5a7a96e70b9a6b8a5779b9e9fa2a6a57171b7a9bda8a57a999c9ea3a47170b7aabcaaa5a3799a9d9da37172b7abc0ada9a6a37c999e9f7171b7aac0b1aca8a6a27e9ea17071b9abc2b1afaba9a6a780a07172baadc3b2afafaca8aaa981805bb0afb1b4b3b6b7b8716e6db6bb779fa1a1a6aaa8a971726eb8bba9789d9da1a2a8aa737274b8bdaba67c9c9fa0a4a5767574b9c0acaaa57f9f9da1a4747475b8bfb0aca7a7819b9d9f747575b8c0b3aeaaa8a3809da0737476b9c1b4b2aeaaa6a781a1747676bcc2b4b2b1aea9abac8480ced5d9dbdfdfdfe1b8b8b6b5ded0cfd0d2d2d5d5d5b7b7b7b6e1dacfcccdced3d6d6b7b8bab8e5dbd7cfc8caced2d6b8b6b9b9e9dbd7d4cdc7cad0d2b4b7b7b9edddd9d5d1cfc7c9cfb2b8b8b8ede0ddd9d4d0cfcacfb5b9b8bbeee1e1ddd8d4d6d0ceb6b9babaeee3e1e2ded9d9dad280abaeaaacacadb05856534f8666b2adb3b6b7b8b775797772b4bc7ea5a6a9aaadae77777978b5bcab7fa2a5a7aaaf7b7b797bb4bcadaa83a4a4a9aa7b7b7c7cb7c0b1aba987a1a2a57b7b7c7db5c1b3b0adac86a3a67b7d7b7cb7c1b7b2afacab88a87b7c7d7db8c3b8b6b0adb0af8880a5a6a9a5a8a76e6c69655653b29fa3a6a7a7a95555535186ba5eada9b3b0b5b674777572aea8b97c9fa4a5aaac77767776b0a9b8a87f9fa5a5ab79797978afacbbaba8819ea3a579797b7ab1adbcadaaa684a3a5787b7c79b0aec0b1afaaab85a57a7a7a7ab2aec2b4b1acadaf88809c9f9ea29f6b676765565491afa0a1a6a7a86b6c69665f9855aa9da0a2a8a75251535086bab860acafaeb2b674737273a7a6a2b57fa0a1a7a676777576a8a7a7b8a9829ba0a576747575a8acaab8aaa580a3a577767675a7abadbdada8a984a378757677a9aeacc1b0adacae8880939496956967646057538f8fafa0a1a1a0696966645d945493ad9ea29fa16a69686666979756a8999e9fa44d4f4f5286bbb6b35dacababb2737271739ea8a4a0b67a9ca2a3727573729fa9a6a4b6a67ea5a4737574739ea9aaa8b8a7a880a673747375a0aaaaaabeadabad82808c8b8e6564616056518b8f91aea09fa1676765625f92548e8faa9fa0a266666764669593528ba89a9da4676767676f97969357a6959d9e4a4e4d4e86b9b6b4b05da9adac6e72706e92a6a4a2a0b07a9ea16e72706f95a6a8a6a2b4a77aa36f71727095a7a7a8a7b9acab808088876664605e57528a8d9291b3a0a0656764615e8f528b8e93aea2a066666964679291568e8eac9da2676866666f979892578fa89a9f65666767779999989758a4999e4b4c4c4d86bdb9b7b3af5ea9af6f71706e8fa6a7a5a2a0b67da56f70716f8fa7a8aaa5a2b9aa7b80856663636056518c8c8f9299b29d666664605c91548b8c8f91b5a06765656465958f558c908faf9f676666666f989392579090ae9d64676667789a969593578ea99d666867657f9e9b98979258aa9a4b4c4d4c86bebebab6b3b45cb06f7170708ea8a7a6a5a1a2b97e806665625f56528a8c8e939894b5656663615c9150898f919796b16466646465928f52878b9294b0686765666d95928f578a8d8faf65676564789a979493568990ae646566647e9c9a979593578daf64686765809d9e9a99969658ae494d4b4d86bebdbcb9b6b6b75e80bdb9b5b14da9abafb3b6b9b8b0a4a19e9ab26e97989ba1a1a4b0a2a3a09db7a06e96989ca0a5b0a1a1a2a0b9a19f7095999d9fada1a1a1a1bea6a29e72979a9cada3a3a2a3c3aaa6a2a0769b9fada3a4a2a1c3aea9a5a3a4789faea4a3a3a4c4aeada9a6a8a87a80bcb8b44daaabafb3b5b5b768b3a4a09eb771989c9ca0a3a367b2a5a39fb6a07296999ca1a368b1a4a4a2b9a3a07597999d9f68b1a4a3a5bba6a39f76979a9d69b1a5a5a4c0aaa6a4a1789b9e69b2a4a5a4c0adaaa6a4a5799e69b3a6a5a6c2adadaba6a8a87b80bbb652abb1adb1b4b6b76b6bb3a3a0b5729c9c9fa2a5a46c6cb2a6a2baa377979ba0a1a46c6cb1a7a4b7a5a276979b9ca26c6cb1a7a7bca8a4a1799a9a9d6d6eb3a8a7c0aba8a4a17b9ba16c6fb4a8a7c1aeaba7a3a57c9e6d6fb4a9a8c2afaeaca8a9a98080ba55adadb0afb4b5b86c6d6bb2a3b7749b9f9fa5a8a76e6f6fb2a5b8a576999ca1a3a6706f70b3a7bca7a4799b9da0a56f706fb2a9bcaaa6a27b9a9c9e6f7171b3aac0aea9a7a37e9c9f71716fb3aac0b1ada9a5a67fa06f7171b4abc1b1b0aca7a8aa808059afafb0b2b4b4b56f706e6bb2b9759ea1a3a6a8a97171716fb2b9a8799d9fa2a3a774737272b2baa9a67c9c9ea0a272747474b3bfaca9a5819d9ea173747474b3bfb0aca8a7809da072747574b3bfb3afaaa7a582a074757474b5c0b3b2afabaaaa8380d2d7d8dce1dfe2b6b8b6b5b3dfd2cfd1d1d4d7d8b5b7b6b5b6e1dacfcccdcfd4d8b7b7b6b7b6e5dcd7d0caccced1b2b4b6b6b7e8dcd6d3cec8caceb2b7b8b7b9eddddad5d1d0cccfb2b7b7b7b7eee2dddad4d6cfceb4b7b8bab8eee1e2ded9dbdad080a2a7a7a6a8a757575654538767aaafb0b6b1b27876777574afb87ca4a6a6abae7977797978aeb8aa82a4a3a8aa787a7a7a7cb0baadab81a3a4a5797d7d7d7eb1beb0aca987a8a77c7b7d7c7cb1bfb3afabae87a77a7c7e7e7eb3c0b7b4aeafae88809c9da0a0a16c6d6d69685e54af9ba1a2a9a6565557535286b760aaabb0aeb57677747673a7a5b57ca2a2a5ab7578767676aaa7b5a880a0a2a5797879787aaaabb9a9a682a2aa777979787ba9abbaaeaaaa84a5797b79797cabaebfb2acaeac8580969897976a6c6a65655c5495ae9d9fa4a46a6b6b6a65659654a9999da3a3535552555386b5b25ea6acadb173747273759da4a3b1799f9fa47676757576a0a6a6b5a680a4a67576767677a0abaab7a8a97fa27877767578a0abacbaaaabab83808d8f90676a6664615e538d90ad9fa49f66696967646694568fab9da1a3686a6767686e999556a5989ca14c4f52525286b7b2b05ba8aaad707372717295a7a4a0b27a9ea46f7375737396aaa5a4b1a77ea5727473727496a9a9a7b8abab81808787656764615e5c51889090ab9f9c6665666461638f528a8faa9b9d65666664656e9291558aa79b9a62666764667796959358a0969a494d4e4f4f86b7b3b1ad5ca6aa6b70706f6f8fa6a3a29db27ba06d717171708fa6a7a5a1b6ab7b8089636764635f5c52868a8f92ae9d6468686360638e528a8f92ab9e66666566656d9291558a8fa99c646667656776979192558ba69964686665657f9a98949559a79b4c4e4e4d5086bab7b3afb061ab6f717071728ea7a8a5a0a3b47d8064676361605c508a8b8e9394b06465646262648f51888a9393b168656666656c918e558a8d93aa62656665667595929155898daa63686666667f99969594568da763676765667f9e9996959759a74b4c4c4d4f86b9bbb7b3b5b35e80c1bcb8b5b14da8abaeb3b9baaaa3a3a09d9bb46f97999d9fa4aaa2a1a29f9db69e71979a9c9fa6a2a2a3a2a1baa39f7396989ea6a2a2a3a3a4bea7a39f769b9ea7a3a3a4a3a5c2aba6a3a4789fa7a4a4a3a3a4c3aeaba6a8a97980bbb8b3b14ca7aab0b2b5b664aaa39f9e9ab26e95999ca1a366a9a2a39e9db59f71979a9d9f65a8a1a1a29eb8a29f73969b9d67aaa2a2a1a2bda6a39f749b9d67aaa3a3a3a3c1aaa6a3a3769e67aaa2a2a3a3c2aeaaa6a6a87880bab7b34fabaaafb3b6b66968aca3a09eb775959a9ea0a46968aaa6a29fb4a17398999da2686aaaa4a5a1b8a3a07697989d696baba4a4a5bca6a49f799c9f6b6caba6a5a5c0aba8a3a5799f6b6caba6a5a6c1afaca7a8a97d80b9b454a9aeadb1b5b66a6a6baba29fb474999b9ca1a66d6d6daca6a2b8a278989b9ea26c6c6caca7a3b8a6a277979b9e6c6d6caca6a7bba8a4a07a9a9e6e6f6faca8a8c0aca8a4a67e9f6e6f6dada8a8c0b0ada8a8aa7e80b758adacaeafb2b46d6d6d6baba3b575989ea1a6a86f6e6d6faba4b6a5799b9ca0a171717171aca7b9a8a47d999da070717070ada9baaaa7a27d9e9f72737272adaabfaeaaa6a680a171717272adaabfb2aea8a8ab80805aabacacb3b1b06e6e6f6e6cabb5759da0a2a6a97170717170abb6a7789d9ea3a37171727173acb7a9a57b9b9ea07373767474adbbada8a482a19f7374747575aebcafaba7a97fa27473747676aebdb3aea9aaab8380cfd5d7dce1dfb4b5b6b4b4b4ded2d0ced1d2d7b5b4b4b6b4b4e1dacfcbcdd0d4b0b3b4b4b4b6e5dbd7cdcacacdb3b4b4b5b5b7eadcd8d2cecbd1b3b6b6b6b7b9eededad5d6d1cfb3b5b6b7b7b7eee2ded9dbdbd1809c9da0a3a15758595957558567acabb0b1b07a7875777576a6b57fa1a4a5ad787979787878a7b4a77f9ea3a47b7a797a7b7da8b6aaa784a3a47a7d7d7e7d80aabbaeaaaa88a67b7b7c7d7e80aabdb1adadb18880959798976e6d6d6c69686755a89b9ea2a556545758565686b261a4aaabad7674777577769da1b07ca0a1a47877787777789fa5b2a77fa4a37b797a78797ba0a9b6a7a986a7797a787a797aa3acb6acabad87808f8a946c6a6b6a686564558fa99da2a46b6c6b6c6a696f9455a3989da351525554575686b0ae62a5a9a771737472767596a4a1ad7da3a473757776787799a7a5b2a782a374747677747898aba7b1aaab8280888668686965636163548c8ca69ba169676a6867646d92548ca5979d65686769696776959556a0969a4f505252535585b2acab5ea3a87173737372728fa4a19eb27da17173747372738fa8a5a3b2a87f8085656565626160624f878c91ab9c6565636563616c8e508b8aa49963656564666275938f5489a3986666666665667d94939155a19a4b4d4e4e515386b2aeabaa5ea76d72707071708ea5a09e9db37b80676566625f5e6551878a8a91aa6765646563616b8c518c8c8eab646463646564748e8f54898da66367666767687d94928f578ea56667676666687e989593955ba14c4e4d4d4f5286b6b5afb0b15f80bfc0bcb8b5b04da8afaeb4b7a2a3a2a39f9e9ab46f979a9ea19da2a2a2a2a09eb89f72959a9f9ea3a2a2a2a4a2bca4a0739a9d9ea4a2a2a1a3a4c1a7a5a5779fa0a5a3a4a4a4a5c5aba7a8ab7a80bfbcb6b4b04fa5acaeb3b666a2a2a3a09e9ab370979a9da066a1a2a1a29f9eb59f72959a9c66a1a2a2a2a2a1b9a39f759b9b67a2a2a2a2a2a4bea7a3a3759f69a3a4a5a4a3a4c3aba7a7a97b80bab7b3af4fa5abaeb2b66466a1a3a09d9ab170969a9b9e6565a0a2a39f9db49f7295999d6667a1a1a1a2a1b9a29f74999e6768a1a2a2a2a3bda7a3a3779e6769a2a3a3a3a4c1aba6a7a87a80b9b5b051aaaaadb1b4696969a4a39f9db575979a9fa2696a69a2a6a29eb3a176979a9f6a6b6aa3a4a4a3b9a4a0789a9e6b6b6ba3a5a5a5bba7a4a47a9f6b6c6ca4a6a7a6c0aca7a7a97d80b6b457a8acacaeb26c6a6b6ba2a29fb274999b9ea26d6d6c6da3a5a2b6a278979c9e6c6d6d6ea4a8a5b7a5a1799a9f6e6f6e6ea3a8a8baa9a5a47da06e6f6e6fa6a9a8bfaea8a8aa8080b457a7a8acaeb16d6d6c6e6ca29fb277999da0a36c6e6f6f6fa3a3b2a379979ca07071707271a4a6b8a7a37d9aa06f72717172a4a9b7aaa4a57da07073717272a6abbcada8a8aa81805ba7a8aaacae706f6e706e6ea2b1769c9ca2a3707070717271a3b1a579999ea0727371727375a4b4a8a37d9e9f747474757577a6b9aba6a681a1747574757577a6b8aea9a9ac8280d1d2d8dae0b5b4b2b4b4b3b3dcd1cfd1d0d1b0b3b2b3b4b4b5e1d9d0cacbceb1b4b2b3b6b6b6e5dbd5cfcdd0b2b4b3b4b5b7b9eaddd7d8cfd2b4b6b5b5b8b9b9eeded9dadcd08096989a9b575b5a59595a5b8664a8a5a5ae777877797779779dae7f9da2a579797977797c7b9fafa583a0a27a7a7c7a7b7c7fa0b2a8a885a27e7d7b7e7d7f80a2b6adaaab8c808f91936d6c6d6e6e6a686e54a5979da0555657595a595986ac62a0a3a87376777676787795a1ab7d9ea37477767978787b98a5aea682a5767b78797a7b7d99a6afa9aa8280888a6b6b6b6b6866666d548ba2999e68696b6b6b6a687790549d96995153545457595a86aba861a4a6717474767576798fa09eaa7ea37476767777767a93a4a0b0a882808b6865686a6664616c538b8da49b64676868686566758d5488a19866696869686a6a7d928e559f954d4e505254575a85aca8a95da67073737473747590a29d9eb08180656463656261616b5185888aa061656364666162738a5387879f636665656667667b908a54889f646663676566697d928e8f55a24c4d4b4f50515786ada8abac5e80c0bfbebbb8b4b04da9adafb593a4a3a1a2a09c9bb37095999d95a3a2a1a2a3a19fb89f729a9d94a3a3a2a1a3a4a1bca4a4759f95a4a3a1a2a4a3a5c1a8a7a87880bfbdbab7b4b04fa7acafb46598a3a1a1a09e9ab171999a9e6599a4a2a3a3a09eb7a073999e6798a4a3a1a2a4a0bba3a4779d6898a3a3a3a4a4a4bfa7a8a87980bebab7b2b04fa8a9aeb1656596a3a39f9e9bb171969a9f666697a2a1a3a09fb5a0749b9d686798a2a4a3a3a3b9a3a4769d696999a3a4a4a3a6bea7a8a87880b7b5b0ae51a4aaaeb166666496a19f9c9ab071969a9c67666798a3a2a09db49f749a9e67686898a2a2a4a1b9a3a3769e69686799a3a3a3a4bda6a7a87880b6b3af54a8a9acb06a696a6999a29f9db276979a9d6a6a6b699aa4a39fb1a0779b9d6a6b6b6a99a5a6a2b6a3a3799f6d6b6c6b9aa6a5a6bba8a8a87c80b3b055a4a9a9ae6b6b6b6b6b99a19daf769a999e6d6e6e6d6d9ba4a1b3a2789a9d6d6e6e6d6d9ba7a4b4a5a37c9c6e706f6f6f9ca8a8b8a8a8a97b80ae59a2a3abab6d6e6d6e6f6e999eac76979b9d6f6e6f6f6f729ba1afa2799a9c7171727172739ca5b5a5a47d9d7171727170739ca9b5a8a7a77f805ba1a2a6a96f706f6f6f707099aa7897999f717171707274739aaba17a9a9d737272727374779caea4a37e9e767674757677799eb4a7a6a88280ced5d6dcb0b2b1b1b1b1b1b2dcd1cecfd0b1b4b3b2b2b3b5b3e0d9cfd1d3b2b4b3b1b3b5b7b5e4dbdacfd1b4b5b3b4b4b6b6b9ebdcdcdecf808c918c5857595b5c5e5f6085669d9da076787776797a7b7d94a4819e9f777a7b79787a7c7f98a6a4829e787a7c7c7a7b7e8299aaa7a784808a8c6a6c6e6d6d6d6b6c78549a9395545857575a5c5e5f86a4659ba07277767676777b7a8e99a57f9d77777977787a7d7e939da8a3808089686a686a6b69676a7453859d95696b6a6b6a6d6d6c7e8c549c945353535457585e5e86a4a2629c747576767477777a8f989aa880806366666666666565755182859b64656668676a6a6a7a8755869b6668686669696d6d7d8c8d559d4d4f51515256595e86a3a4a45d80c1c1bfbfbcb7b4b253aeaeb68ea7a6a4a4a6a3a09eb8749ea18fa6a5a5a3a5a5a4a1bca975a190a8a7a5a4a6a6a8a4c0acab7980bfbdbeb9b6b2b050a7acaf628fa5a3a1a3a19e9bb2729c9d6490a4a4a4a2a5a09eb7a4749f658fa4a4a3a2a4a4a2baa8aa7980bdbdb9b4b2ae4fa7abb063668fa4a3a3a19f9cb1729b9d64678fa4a4a2a4a29fb5a5769f666890a4a2a3a4a5a3bba7a77880bcb8b5b0ae51a5acac6466678fa3a4a09f9db0739a9e6568678fa4a3a4a09fb3a4779e6669688fa3a4a3a5a3b9a8a97980b6b2aeab52a3a8ac656766668ea3a19d9aad73989e666867688fa2a4a19db2a3759c676969688fa3a3a3a1b6a7a87980b3afab55a5a5aa686b6a696a91a29e9caf76999d676b6a6a6a90a5a2a0afa3769d686c6c6b6b91a4a6a2b4a7a77980aeab579fa4a56a6c6c6c6c6e909f9dab779b9d6b6d6f6e6e6f91a2a0afa4799c6c6e6e6f6e6f93a6a3afa6a57a80a9599c9fa46b6e6d6e6d6f708f9ba6789a9c6d707070707174939fa8a17a9c7073727272727594a3ada5a67f805c999b9b6c6f6f6e6e7272748fa279959a6f7172717173757792a4a07b99717373727274777b94a7a3a27f80cfd4d8b2b3b2b1b1b3b2b2b1dccfd3d6b2b2b3b1b1b3b4b3b4dfded0d5b3b3b3b1b0b1b5b6b6e3e0e0d080898b545959595f60616568866697997579797978777d7f838fa08199767b797b7b7b7c818591a09f8480896c6c6c6d6f6e6f6f717d56948e4e57585a5b5e63646a869c6498767476777778797f8391959f7f8067696b6c6a6d6b6d717b547f94676c6b6a6b6c6e71737e8555974e515456585b5e666a869d9d6580c1c0bfbfbebbb9b4b555b3b787a6a6a5a4a4a5a3a09ebd75a287a7a6a6a4a4a4a7a4a2c1ac7980bfbdbebebab6b4b051adb16288a4a3a2a0a3a09e9cb7759f6389a4a3a3a3a3a3a29ebca87780bebebcb9b6b2ae53acae626788a4a2a2a2a19e9bb7759e646688a4a2a1a2a4a29ebaa87880bdbbb8b3b0ac54a9ae64666688a2a2a4a19e9bb4759d65686787a2a2a3a4a39eb8a87780bbb7b3afab54a7ab6567686688a2a2a09d9ab1759e6768696789a3a3a4a09db5a87980b3afaca853a5a8646866676787a1a09c99af759c656868676887a1a39f9cb3a67780afaba752a3a3686c6b6a6a6b8aa09d98b0789b686b6a6a6b6b8aa39f9cafa57880a7a4569da46a6d6b6b6c6d70899b99a976996b6f6d706e70718ca09caea57c809f5a9a9d6b6e6e6d6e6e72748894a377976d706f6f707173768c98a49f7c805d94926e707071717275767b899c7a926f7273727272777a7e8b9c9b7d80d3d5b1b2b1b0afb0b2b1b2b1e0cdd4b1b3b1b1b1b0b3b4b5b4e5e0cf80884f5455585a5c6063696f8663897176757678777a7f81878f927e80666a6b6c6b6a6f6f737a7d55864d51515555595e63696d868e6180c2c0c0bfbfbfbbb7b8ba55b688a7a7a5a4a5a4a5a3a0a1c27780c1bfbdbdbebab6b3b553b16288a4a3a1a2a1a2a09d9ebc7680bebebdbdb9b5b2b453b0646688a3a3a2a1a3a09e9ebb7780bcbdbcb7b5b1b152ae64676687a3a2a1a3a19d9eb97680babbb7b2afb054ad6567666789a1a1a2a19d9eb77780b7b4afabad54a7656869676887a0a19f9b9db37780afaaa7a753a5656767676768879f9d9999ae7780a9a3a456a3686b6b6a6b6c6d899c9897ad7880a09f579b6b6c6d6b6d6d7075899595a37980975c936c706f6f6f7173777b898e9b798059846b6e6e6e6e6f71777a82898b7880d8b1b0aeaeafaeafb1b1b1b4e3ce804b51535256595b61696f7f865f80c2c0c0c0c0bfc0bbbdbcbf5680c1bfbfbdbdbfbab6b7b95380bfbebdbcbeb8b5b6b85480bebdbdbcb8b3b5b75480bbbabab6b2b3b45780b7b7b3b0afb15580b3afababad5480a9a5a5a75280a0a1a15580989956808758805680"

STACK = 3000
ALLPOT = 6000.0


def _tables():
    q = np.frombuffer(bytes.fromhex(EQHEX), dtype=np.uint8).astype(np.float64) / 255.0
    U = np.zeros((169, 169))
    iu = np.triu_indices(169)
    U[iu] = q
    E = U.copy()
    il = np.tril_indices(169, -1)
    E[il] = (1.0 - U.T)[il]
    np.fill_diagonal(E, 0.5)
    combos = [(a, b) for a in range(52) for b in range(a + 1, 52)]
    C0 = np.array([c[0] for c in combos], dtype=np.int64)
    C1 = np.array([c[1] for c in combos], dtype=np.int64)
    CLS = np.array([hand_class(a, b) for a, b in combos], dtype=np.int64)
    idx = np.full((52, 52), -1, dtype=np.int64)
    for k, (a, b) in enumerate(combos):
        idx[a, b] = k
        idx[b, a] = k
    M = np.zeros((1326, 52))
    M[np.arange(1326), C0] = 1.0
    M[np.arange(1326), C1] = 1.0
    compat = (M @ M.T) < 0.5
    A = np.zeros((1326, 169))
    A[np.arange(1326), CLS] = 1.0
    W = A.T @ compat.astype(np.float64) @ A
    ncomb = A.sum(0)
    pct = np.zeros(169)
    for k, (a, b) in enumerate(combos):
        pct[CLS[k]] = preflop_percentile((a, b))
    pop = np.array([bin(i).count("1") for i in range(8192)], dtype=np.int64)
    return E, W, C0, C1, CLS, idx, ncomb, pct, pop


EQ, WM, C0, C1, CLS, CIDX, NCOMB, PCT, POP = _tables()
UCLS = 1.0 - PCT
S0, S1 = C0 & 3, C1 & 3
R0, R1 = C0 >> 2, C1 >> 2
WINDOWS = [0x1F << i for i in range(9)] + [(1 << 12) | 0xF]
KIND_IX = {"bet": 0, "raise": 0, "call": 1, "check": 1, "fold": 2}

TAU = 0.035
GRID = np.linspace(0.0, 1.0, 101)
TAU_PF = 0.02


def _sig(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40, 40)))


def band(q, lo, hi, tau=0.04):
    out = np.ones_like(q)
    if lo is not None and lo > 0.0:
        out = out * _sig((q - lo) / tau)
    if hi is not None and hi < 1.0:
        out = out * (1.0 - _sig((q - hi) / tau))
    return out


def replay(hist):
    """Annotate each action with its context key and the action index."""
    c = [50, 100]
    tot = [100, 150]
    st = 0
    nr = 0          # bets/raises this street (preflop: raises beyond the blind)
    out = []
    first = True
    ag = [0, 0]
    for (s, seat, kind, amt) in hist:
        if s != st:
            st = s
            c = [0, 0]
            nr = 0
        other = 1 - seat
        to_call = c[other] - c[seat]
        pot = tot[0] + tot[1]
        if st == 0:
            if first:
                key = "sbf"
            elif to_call == 0 and nr == 0:
                key = "bbl"
            else:
                key = ("pf", min(max(nr, 1), 3), seat)
        else:
            if to_call == 0:
                key = ("open", st)
            elif nr <= 1:
                p0 = pot - to_call
                key = ("f", st, 1, 0 if to_call < 0.6 * max(p0, 1) else 1, min(ag[other], 3))
            else:
                key = ("f", st, 2, min(ag[other], 3))
        out.append((s, seat, kind, key, to_call))
        first = False
        if kind == "call":
            pay = to_call
            c[seat] += pay
            tot[seat] += pay
        elif kind in ("bet", "raise"):
            pay = amt - c[seat]
            c[seat] = amt
            tot[seat] += pay
            nr += 1
            ag[seat] += 1
    return out


class Bot:
    name = "g1-freeform"

    def __init__(self):
        self.S = {}
        self.Tc = {}
        self.cnt = {}
        self.rng = random.Random(12345)
        self.nrng = np.random.default_rng(54321)
        # noise-mode share: EM estimate from showdowns (prior 0.05 with weight 20)
        self.bn_sum = 1.0
        self.bn_n = 20.0
        self.hand = None

    # ---------------- opponent model ----------------
    # Honest mode: in each spot (key) the opponent folds/checks below threshold lo on
    # absolute hand strength u (0..1), bets/raises above hi, calls between. Thresholds are
    # fitted online (stochastic approximation) so predicted frequencies, given the range we
    # hold at that moment, match what it actually does. Noise mode: the opponent acts at its
    # base frequencies regardless of cards; its share is estimated from showdowns.
    def prior_T(self, key):
        if key == "sbf":
            return [0.3, 0.55]
        if key == "bbl":
            return [0.0, 0.7]
        if key[0] == "pf":
            return {1: [0.4, 0.88], 2: [0.85, 0.95], 3: [0.9, 0.97]}[key[1]]
        if key[0] == "open":
            return [0.0, 0.55]
        if key[0] == "f":
            if key[2] == 1:
                return [0.4 + 0.05 * key[3], 0.9]
            return [0.65, 0.95]
        return [0.5, 0.9]

    @staticmethod
    def fine(key):
        return key[0] == "f" and len(key) >= 4 + (key[2] == 1)

    def stats_of(self, key):
        st = self.S.get(key)
        if st is None:
            st = [np.zeros(101), 0.0, 0.0, 0.0]   # sum of survival curves, n, n_agg, n_fold
            self.S[key] = st
        return st

    def getT(self, key):
        t = self.Tc.get(key)
        if t is not None:
            return t
        st = self.stats_of(key)
        if self.fine(key):
            cs = self.stats_of(key[:-1])
            if cs[1] > 0:
                k = 4.0 / cs[1]
                surv = st[0] + k * cs[0]
                n, na, nf = st[1] + 4.0, st[2] + k * cs[2], st[3] + k * cs[3]
            else:
                lo, hi = self.prior_T(key[:-1])
                surv = st[0] + 4.0 * (1.0 - GRID)
                n, na, nf = st[1] + 4.0, st[2] + 4.0 * (1 - hi), st[3] + 4.0 * lo
        else:
            lo, hi = self.prior_T(key)
            m0 = 4.0
            surv = st[0] + m0 * (1.0 - GRID)
            n, na, nf = st[1] + m0, st[2] + m0 * (1 - hi), st[3] + m0 * lo
        hi = self.solve(surv, na)
        lo = 0.0 if self.no_fold(key) else self.solve(n - surv, nf, increasing=True)
        lo = min(lo, hi)
        t = (lo, hi)
        self.Tc[key] = t
        return t

    @staticmethod
    def solve(curve, target, increasing=False):
        """Grid point where the curve crosses target (curve monotone)."""
        c = curve if increasing else -curve
        tg = target if increasing else -target
        j = int(np.searchsorted(c, tg))
        if j <= 0:
            return 0.0
        if j >= 101:
            return 1.0
        c0, c1 = c[j - 1], c[j]
        f = (tg - c0) / (c1 - c0) if c1 > c0 else 0.0
        return float(GRID[j - 1] + f * 0.01)

    @staticmethod
    def no_fold(key):
        return key == "bbl" or key[0] == "open"

    def base(self, key):
        c = self.cnt.get(key)
        if self.no_fold(key):
            a = np.array([1.0, 1.0, 0.0])
        else:
            a = np.array([1.0, 1.0, 1.0])
        if c is not None:
            a = a + c
        return a / a.sum()

    def beta(self):
        return min(max(self.bn_sum / self.bn_n, 0.005), 0.9)

    def honest_probs(self, key, u):
        lo, hi = self.getT(key)
        tau = TAU_PF if (key == "sbf" or key == "bbl" or key[0] == "pf") else TAU
        pr = _sig((u - hi) / tau)
        if self.no_fold(key):
            pf = np.zeros_like(u)
        else:
            pf = 1.0 - _sig((u - lo) / tau)
        pc = np.clip(1.0 - pr - pf, 0.0, 1.0)
        return pr, pc, pf

    def learn(self, key, ix, u, w):
        tot = w.sum()
        if tot <= 1e-300:
            return
        bins = np.minimum((u * 100).astype(np.int64), 99)
        h = np.bincount(bins, weights=w, minlength=100) / tot
        surv = np.concatenate((1.0 - np.concatenate(([0.0], np.cumsum(h)[:-1])), [0.0]))
        keys = [key, key[:-1]] if self.fine(key) else [key]
        for kk in keys:
            st = self.stats_of(kk)
            st[0] = st[0] + surv
            st[1] += 1.0
            if ix == 0:
                st[2] += 1.0
            elif ix == 2:
                st[3] += 1.0
        self.Tc = {}

    # ---------------- per-hand state ----------------
    def reset_hand(self, hand_id, seat, hole):
        self.hand = hand_id
        self.hole = hole
        self.seat = seat
        self.opp = 1 - seat
        self.wch = np.ones(169)
        self.wkh = None
        self.wkn = None
        b = self.beta()
        self.lh = math.log(1 - b)
        self.ln = math.log(b)
        self.done = 0
        self.scache = {}
        self.snaps = []

    def strengths(self, board):
        nb = len(board)
        if nb in self.scache:
            return self.scache[nb]
        h = self.hole
        used = set(board) | {h[0], h[1]}
        mask = np.ones(1326, dtype=bool)
        for cd in used:
            mask &= (C0 != cd) & (C1 != cd)
        li = np.nonzero(mask)[0]
        b = np.array(board, dtype=np.int64)
        ranks = np.zeros(1326, dtype=np.int64)
        c0l, c1l = C0[li], C1[li]
        rl = np.array([eval_hand(int(c0l[i]), int(c1l[i]), b) for i in range(len(li))],
                      dtype=np.int64)
        ranks[li] = rl
        srt = np.sort(rl)
        n = len(rl)
        u = np.zeros(1326)
        u[li] = (np.searchsorted(srt, rl, "left") + np.searchsorted(srt, rl, "right")) / (2.0 * n)
        if nb < 5:
            bs = [0, 0, 0, 0]
            bm = 0
            for cd in board:
                bs[cd & 3] += 1
                bm |= 1 << (cd >> 2)
            fd = np.zeros(1326, dtype=bool)
            for s in range(4):
                cnt = bs[s] + (S0 == s) + (S1 == s)
                fd |= (cnt == 4) & ((S0 == s) | (S1 == s))
            m = bm | (1 << R0) | (1 << R1)
            sd = np.zeros(1326, dtype=np.int64)
            for w in WINDOWS:
                pc = POP[m & w]
                sd += ((pc == 4) & (pc > POP[bm & w])).astype(np.int64)
            bonus = 0.22 * fd + 0.07 * np.minimum(sd, 2)
            if nb == 4:
                bonus = bonus * 0.6
            u = u + bonus * (1.0 - u)
        res = (mask, ranks, u)
        self.scache[nb] = res
        return res

    def ensure_combo(self, board):
        if self.wkh is None:
            h = self.hole
            blk = np.ones(1326)
            for cd in (h[0], h[1]):
                blk[(C0 == cd) | (C1 == cd)] = 0.0
            self.wkh = self.wch[CLS] * blk
            self.wkn = blk
        mask = self.strengths(board)[0]
        self.wkh = self.wkh * mask
        self.wkn = self.wkn * mask
        if self.wkh.sum() <= 1e-12:
            self.wkh = self.wkn.copy()

    def pis(self):
        d = self.ln - self.lh
        pn = 1.0 / (1.0 + math.exp(-min(max(d, -50), 50)))
        return 1.0 - pn, pn

    def items(self, street):
        """(u, honest density, noise density) over classes (preflop) or combos."""
        if street == 0:
            mh = self.wch * NCOMB
            dh = self.wch / mh.sum()
            dn = np.ones(169) / 1326.0
            return UCLS, dh, dn
        u = self.scache[max(self.scache)][2]
        dh = self.wkh / max(self.wkh.sum(), 1e-300)
        dn = self.wkn / max(self.wkn.sum(), 1e-300)
        return u, dh, dn

    def narrow(self, street, kind, key, board):
        ix = KIND_IX[kind]
        if street == 0:
            u, wh = UCLS, self.wch * NCOMB
        else:
            self.ensure_combo(board)
            u, wh = self.strengths(board)[2], self.wkh
        self.learn(key, ix, u, wh)
        if ix == 2:
            return
        pr, pc, pf = self.honest_probs(key, u)
        b = pr if ix == 0 else pc
        k = float((wh * b).sum() / max(wh.sum(), 1e-300))
        bp = float(self.base(key)[ix])
        self.lh += math.log(max(k, 1e-12))
        self.ln += math.log(bp)
        if street == 0:
            nw = self.wch * b
            if nw.sum() > 1e-12:
                self.wch = nw
        else:
            nw = self.wkh * b
            if nw.sum() > 1e-12:
                self.wkh = nw
        self.snaps.append((street == 0, b, bp))

    def sync_hist(self, hist, board_full):
        ann = replay(hist)
        for i in range(self.done, len(ann)):
            s, seat, kind, key, _ = ann[i]
            if seat == self.opp:
                self.narrow(s, kind, key, tuple(board_full[:[0, 3, 4, 5][s]]))
        self.done = len(ann)
        return ann

    def sync(self, v):
        return self.sync_hist(v.history, v.board)

    # ---------------- equity ----------------
    def pf_eq(self, wvec):
        i = hand_class(self.hole[0], self.hole[1])
        m = wvec * WM[i]
        t = m.sum()
        if t <= 1e-300:
            return 0.5
        return float((m * EQ[i]).sum() / t)

    def post_samples(self, board):
        """Returns (win array, combo index array) for MC or exact river."""
        mask, ranks, u = self.strengths(board)
        nb = len(board)
        h = self.hole
        if nb == 5:
            me = eval_hand(h[0], h[1], np.array(board, dtype=np.int64))
            li = np.nonzero(mask)[0]
            win = (ranks[li] < me) * 1.0 + (ranks[li] == me) * 0.5
            return win, li, True
        w = self.weff
        p = w / w.sum()
        N = 170
        ids = self.nrng.choice(1326, size=N, p=p)
        used = set(board) | {h[0], h[1]}
        deck = [c for c in range(52) if c not in used]
        need = 5 - nb
        full = np.empty(5, dtype=np.int64)
        for i in range(nb):
            full[i] = board[i]
        win = np.empty(N)
        rs = self.rng.sample
        for j in range(N):
            k = ids[j]
            a, b = int(C0[k]), int(C1[k])
            got = 0
            for cd in rs(deck, need + 2):
                if cd != a and cd != b:
                    full[nb + got] = cd
                    got += 1
                    if got == need:
                        break
            r1 = eval_hand(h[0], h[1], full)
            r2 = eval_hand(a, b, full)
            win[j] = 1.0 if r1 > r2 else (0.5 if r1 == r2 else 0.0)
        return win, ids, False

    # ---------------- decision ----------------
    @staticmethod
    def eta(E, ip, pot_final, behind, river):
        if river or behind <= 0.5 * pot_final:
            return 1.0
        return (0.92 + 0.16 * E) if ip else (0.74 + 0.28 * E)

    def act(self, v):
        if self.hand != v.hand_id:
            self.reset_hand(v.hand_id, v.seat, v.hole)
        self.sync(v)
        me, op = v.seat, 1 - v.seat
        P = v.pot
        my_total = STACK - v.stacks[me]
        behind = min(v.stacks[me], v.stacks[op] + v.to_call)
        c_me, c_op = v.committed[me], v.committed[op]
        ip = (me == 0)
        street = v.street
        river = street == 3
        allin_add = STACK - my_total
        my_ag = sum(1 for x in v.history if x[1] == me and x[2] in ("bet", "raise"))
        if street > 0:
            self.ensure_combo(v.board)
        u, dh, dn = self.items(street)
        ph, pn = self.pis()
        dhw, dnw = ph * dh, pn * dn
        weff = dhw + dnw
        self.weff = weff
        if street == 0:
            ug, gh, gn, gw = u, dhw, dnw, weff

            def eqw(g):
                return self.pf_eq(weff * g)
            E = self.pf_eq(weff)
            nraises = sum(1 for x in v.history if x[2] == "raise")
            resp_key_raise = ("pf", 1, op) if not v.history else ("pf", min(nraises + 1, 3), op)
        else:
            win, ids, exact = self.post_samples(v.board)
            ug, gh, gn = u[ids], dhw[ids], dnw[ids]
            gw = gh + gn
            base_w = weff[ids] if exact else np.ones(len(ids))
            bw_sum = max(base_w.sum(), 1e-300)

            def eqw(g):
                gg = base_w * g
                t = gg.sum()
                if t <= 1e-9 * bw_sum:
                    return float((win * base_w).sum() / bw_sum)
                return float((win * gg).sum() / t)
            E = eqw(1.0)
        gw = np.maximum(gw, 1e-300)
        mult = NCOMB if street == 0 else 1.0
        wsum = max((weff * mult).sum(), 1e-300)
        dn_sum = float((dn * mult).sum())

        def resp(key):
            hr, hc, hf = self.honest_probs(key, u)
            br, bc, bf = self.base(key)
            R = float((dhw * hr * mult).sum() / wsum + pn * br * dn_sum / wsum)
            F = float((dhw * hf * mult).sum() / wsum + pn * bf * dn_sum / wsum)
            C = max(1.0 - R - F, 0.0)
            sr, sc, sf = self.honest_probs(key, ug)
            g_c = (gh * sc + gn * bc) / gw
            g_r = (gh * sr + gn * br) / gw
            return R, C, F, eqw(g_c), eqw(g_r)

        options = []   # (ev, action)
        self.dbg = []
        # passive options
        if v.to_call == 0:
            if street == 0 and me == 1:   # BB option after a limp
                pf = P
                options.append((E * self.eta(E, False, pf, behind, False) * pf, Action("c")))
            else:
                options.append((E * self.eta(E, ip, P, behind, river) * P, Action("c")))
        else:
            options.append((0.0, Action("f")))
            pf = P + v.to_call
            beh = behind - v.to_call
            if street == 0 and not v.history and me == 0:
                # SB limp: BB may iso-raise
                riso, _, _, e_chk, e_iso = resp("bbl")
                iso_branch = max(-50.0, e_iso * self.eta(e_iso, True, 800, 2650, False) * 800 - 300)
                ev_limp = riso * iso_branch + (1 - riso) * (
                    e_chk * self.eta(e_chk, True, 300, 2850, False) * 300 - 50)
                options.append((ev_limp, Action("c")))
            else:
                options.append((E * self.eta(E, ip, pf, beh, river) * pf - v.to_call, Action("c")))

        # aggressive options
        if v.can_raise:
            if street == 0:
                key = resp_key_raise
                if not v.history:
                    targets = [200, 300, v.max_raise_to]
                elif v.to_call == 0:
                    targets = [300, v.max_raise_to]
                else:
                    pac = P + v.to_call
                    targets = [int(c_op + 0.6 * pac), v.max_raise_to]
            else:
                if v.to_call == 0:
                    targets = [int(0.5 * P), int(P)]
                else:
                    pac = P + v.to_call
                    targets = [int(c_op + 0.6 * pac), v.max_raise_to]
            seen = set()
            for X in targets:
                X = int(min(max(X, v.min_raise_to), v.max_raise_to))
                if X in seen:
                    continue
                seen.add(X)
                added = X - c_me
                if street > 0:
                    if v.to_call == 0:
                        key = ("f", street, 1, 0 if X < 0.6 * P else 1, min(my_ag + 1, 3))
                    else:
                        key = ("f", street, 2, min(my_ag + 1, 3))
                R, C, F, ec, er = resp(key)
                if v.stacks[op] - (X - c_op) <= 0 or v.stacks[me] - added <= 0:
                    tot_c = C + R
                    if tot_c > 1e-9:
                        ec = (C * ec + R * er) / tot_c
                    C, R = tot_c, 0.0
                self.dbg.append((X, key, round(R, 3), round(C, 3), round(F, 3), round(ec, 3), round(er, 3), round(E, 3)))
                pot_final = P + added + (X - c_op)
                beh2 = behind - added
                ev = (F * P + C * (ec * self.eta(ec, ip, pot_final, beh2, river) * pot_final - added)
                      + R * max(-added, er * ALLPOT - allin_add))
                options.append((ev, Action("r", X)))

        self.last = options
        best = max(options, key=lambda t: t[0])
        return best[1]

    def hand_over(self, rec, seat):
        opp = 1 - seat
        if self.hand != rec.hand_id:
            self.reset_hand(rec.hand_id, seat, rec.holes[seat])
        hist = [(a["street"], a["seat"], a["kind"], a.get("amount", 0)) for a in rec.actions
                if "seat" in a and a.get("kind") in KIND_IX]
        self.sync_hist(hist, rec.board)
        for (s, st_seat, kind, key, _) in replay(hist):
            if st_seat != opp:
                continue
            c = self.cnt.get(key)
            if c is None:
                c = np.zeros(3)
                self.cnt[key] = c
            c[KIND_IX[kind]] += 1
        if rec.showdown and rec.holes[opp] is not None and self.snaps:
            a, b = rec.holes[opp]
            lh, ln = math.log(1 - self.beta()), math.log(self.beta())
            for (pre, band_arr, bp) in self.snaps:
                i = hand_class(a, b) if pre else CIDX[a, b]
                lh += math.log(max(float(band_arr[i]), 1e-12))
                ln += math.log(bp)
            d = ln - lh
            self.bn_sum += 1.0 / (1.0 + math.exp(-min(max(d, -50), 50)))
            self.bn_n += 1.0
